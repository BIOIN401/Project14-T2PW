"""App-vs-service equivalence harness (R2.5, new capability). Test-only; no ``src`` change.

* :func:`run_app_arm` drives the real Streamlit app through ``t2pw.batch.driver.run_one`` -- the batch
  driver's own widget path (load, strict mode, paste, "Run pipeline", "Run audit and DB mapping",
  "Generate PWML") -- and captures the ``AppTest`` it built, the canonical payload hash and the PWML bytes.
  Two spies on ``t2pw.service.postpipeline`` record the exact arguments the app handed to
  ``run_post_pipeline_sbml_artifacts`` and ``run_pwml_export``; they call straight through.
* :func:`run_service_arm` starts from the case's text and calls the SERVICE functions directly, as the app
  does: ``run_extraction`` (R3d), then the post-pipeline and the export. ``# TODO(R5)`` marks where this
  becomes ``run_pathway``.
* Every arm runs in its own project root (:func:`isolate`): ``t2pw.paths.PROJECT_ROOT``/``TMP_DIR`` and
  every loaded ``t2pw`` module's binding of them point at it, and the cwd is it. The fixed
  ``outputs/pathway.pwml``, ``tmp/``, ``out/`` and the ``data/`` mapping and enrichment caches (which start
  EMPTY, so every lookup is a recorded call) therefore never touch the checkout.

Record (live LLM, live HTTP, live PathBank DB; through the bounded wrapper, heavy lock). Repeat the same
command until it writes the fixture; each call is one segment (see :data:`MAX_SEGMENTS`):

    python tests/equivalence/harness.py record --env-file <primary .env> --work <scratch dir>
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from equivalence import llm_replay  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "equivalence" / "sour_taste_v2_strict.json.gz"
#: Copied into every isolated root: the app's PWML exporter reads its reference model from
#: ``PROJECT_ROOT/reference`` (``_pwml_reference_path``).
REFERENCE_FILES = ("PW000001.pwml", "PW012926.pwml")
#: The case, verbatim from docs/evaluation_v2/paper_runs_orch755/topics/sour_taste_v2.txt (a pinned id with
#: scope). Committed evidence that strict mode exported a PWML from it: docs/pwml_recovery_sprint/
#: ORCH-767-RESULT.md (sour taste: PWML yes, review_required) and tests/fixtures/orch768 (the
#: ORCH-767/sour_taste_v2-strict leg wrote pathway.review_required.pwml; test_orch768_replay_corpus.py pins
#: that its replay at this tree still writes it). Its full text is fetched ONCE at record time, exactly as
#: the batch runner fetches it (``t2pw.batch.fetch.fetch_papers``), and stored in the fixture.
TOPIC_LINE = "PMC7059786 | Taste transduction: sour | Mus musculus"
MODE = "strict"
#: The equivalence test runs at a NON-DEFAULT "Audit repair timeout": the sidebar's maximum, 1800 s, instead
#: of 240 s, identically when recording and replaying. ``run_post_pipeline_sbml_artifacts`` branches on wall
#: clock time against this budget (postpipeline.py:920/940/976/1131), so at 240 s the audit round a run
#: stops at depends on live LLM latency and a replay (which is fast) takes a different path (R2.5 sec. 8).
#: At 1800 s the loop ends by its own data-driven conditions for any audit that finishes in under ~28 min.
AUDIT_TIMEOUT_SECONDS = 1800
AUDIT_TIMEOUT_KEY = "post_audit_timeout_seconds"
#: The one instant every ``retrieved_at`` stamp reads during a replay (PO ruling 2026-11-05, option (a)).
#: ``t2pw.mapping.enrich_entities._utc_now_iso`` stamps wall-clock UTC seconds into enrichment provenance
#: (lines 502-1173), and the canonical payload hash covers them, so without this no two runs -- the live one
#: included -- share a canonical hash. It is the only clock that reaches the canonical payload (R2.5 sec. 12.4).
FROZEN_UTC = "1970-01-01T00:00:00Z"
#: The second recorded case (R26, additive; the first case above is untouched): an open-access paper in
#: RESEARCH mode, so the equivalence check sees Stage 2 additions, the out-of-scope filter and a non-default
#: export mode (R3d review F1). The requested pathway carries the scope sentence that asks the model to label
#: the paper's dolichol-cycle reaction ``out_of_scope`` (a natural hit was 1 in 182 labelled past runs,
#: docs/webserver/results/R26.md sec. 2). It goes through the app's real extraction-focus box.
SECOND_CASE = {
    "fixture": ROOT / "tests" / "fixtures" / "equivalence" / "farnesol_research.json.gz",
    "topic_line": ("PMC12505894 | farnesol biosynthesis (the dolichol cycle is a different pathway: "
                   "extract its dolichyl pyrophosphate dephosphorylation but label it out_of_scope) "
                   "| Candida albicans"),
    "mode": "research",
    "source": "docs/webserver/results/R26.md",
    # NON-DEFAULT, for this case only: the batch driver compares Stage 0's pathway name with the requested text
    # and would stop on the long scope sentence (R26.md sec. 4). The switch is the driver's documented one
    # (annotate and continue); the check lives in the driver, so neither the app nor the service reads it.
    "env": {"RAG_ELIGIBILITY_STAGE0_CONFLICT_ABORTS": "false"},
    # The graph QA report lists equal-size components in set order, which depends on the process hash seed, and
    # that report is part of the Stage-2 prompt (R26.md sec. 5). So this case records and replays under one
    # fixed seed. It is set when the interpreter starts: see :func:`replay_arms`.
    "hash_seed": "0",
}
CASES = {
    "sour_taste_v2": {"fixture": FIXTURE, "topic_line": TOPIC_LINE, "mode": MODE,
                      "source": "docs/evaluation_v2/paper_runs_orch755/topics/sour_taste_v2.txt"},
    "farnesol_research": SECOND_CASE,
}
#: Keys the extraction publishes that the app and the service must agree on (R26): what the mutations of R3d
#: review F1 change, compared directly, not only through the canonical payload they feed.
PUBLISHED_KEYS = ("export_mode", "stage_one", "stage_two", "final_payload", "out_of_scope_removed_reactions")


def freeze_clock(mp: pytest.MonkeyPatch) -> int:
    """Point every binding of ``enrich_entities._utc_now_iso`` at :data:`FROZEN_UTC`. Returns how many.

    Every stamping site resolves the module global at call time; the scan also catches any module that
    bound the function by name (none does today: ``src/enrich_entities.py``'s star import skips ``_`` names).
    """

    import t2pw.mapping.enrich_entities as enrich_entities

    real = enrich_entities._utc_now_iso
    bound = 0
    for module in list(sys.modules.values()):
        if module is not None and getattr(module, "_utc_now_iso", None) is real:
            mp.setattr(module, "_utc_now_iso", lambda: FROZEN_UTC)
            bound += 1
    return bound


#: The service functions the app arm observes. One spy per function per PROCESS, recording into whichever
#: arm is current (:data:`_ARM`). ``install_spies`` points every ``sys.modules`` binding of the real function
#: (or of the spy, left behind by an earlier arm) at the spy, the way :func:`freeze_clock` does, so a binding
#: made by ``from t2pw.service.postpipeline import ...`` in a module that stays loaded is reached too, not
#: only the attribute the app script re-imports on every AppTest run (review F1).
SPIED = ("run_post_pipeline_sbml_artifacts", "run_pwml_export")
_SPIES: Dict[Any, Any] = {}  # real function -> its spy
_ARM: Dict[str, Any] = {"current": None}  # the arm's capture dict while an arm runs, else None


def _on_call(name: str, args: Any, kwargs: Any) -> None:
    arm = _ARM["current"]
    if arm is None:
        return
    counts = arm.setdefault("counts", {})
    counts[name] = counts.get(name, 0) + 1
    if name == "run_post_pipeline_sbml_artifacts" and "post_call" not in arm:
        arm["post_call"] = deepcopy((args, {k: v for k, v in kwargs.items() if k != "state"}))  # state: not copyable (locks) and bound to its arm
        snapshot = arm["root"].with_name(arm["root"].name + ".at_post_pipeline")
        shutil.copytree(arm["root"], snapshot)  # the on-disk state the app's post-pipeline starts from
        arm["snapshot"] = snapshot
    elif name == "run_pwml_export" and "export_call" not in arm:
        arm["export_call"] = deepcopy((args, {k: v for k, v in kwargs.items() if k != "state"}))  # state: not copyable (locks) and bound to its arm


def _spy(name: str, real: Any) -> Any:
    if real not in _SPIES:
        def spy(*args: Any, **kwargs: Any) -> Any:
            _on_call(name, args, kwargs)
            return real(*args, **kwargs)

        spy.__wrapped__ = real  # type: ignore[attr-defined]
        _SPIES[real] = spy
    return _SPIES[real]


def real_function(fn: Any) -> Any:
    """``fn`` itself, or the real function behind one of our spies."""

    return getattr(fn, "__wrapped__", fn) if fn in _SPIES.values() else fn


def install_spies(mp: pytest.MonkeyPatch, arm: Dict[str, Any], source: Any = None,
                  names: tuple = SPIED) -> list:
    """Make ``arm`` current and bind the spies everywhere. Returns the ``module.name`` bindings patched."""

    if source is None:
        from t2pw.service import postpipeline as source
    mp.setitem(_ARM, "current", arm)
    patched = []
    for name in names:
        real = real_function(getattr(source, name))
        spy = _spy(name, real)
        for mod_name, module in list(sys.modules.items()):
            if module is not None and getattr(module, name, None) in (real, spy):
                mp.setattr(module, name, spy)
                patched.append(f"{mod_name}.{name}")
    return sorted(patched)


def leaves(value: Any, path: str = "") -> Dict[str, Any]:
    """Every leaf of a JSON value by its pointer path, for a field-by-field comparison."""

    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in leaves(item, f"{path}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in leaves(item, f"{path}/{i}").items()}
    return {path: value}


#: The driver fields of a batch paper the app path reads (``_paper_text``, ``_extraction_focus``,
#: ``_requested_scope``, ``_paper_id``).
CASE_FIELDS = ("paper_id", "title", "full_text", "requested_pathway", "requested_organism", "topic")


def fetch_case(cache_dir: Path, spec: Dict[str, Any] = CASES["sour_taste_v2"]) -> Dict[str, Any]:
    from t2pw.batch.fetch import fetch_papers

    topic_line, mode = spec["topic_line"], spec["mode"]
    papers, skipped = fetch_papers(topic_line, limit=1, cache_dir=cache_dir, use_cache=True, screen=False)
    assert papers and papers[0].paper_id == topic_line.split("|")[0].strip(), skipped
    case = {name: str(getattr(papers[0], name, "") or "") for name in CASE_FIELDS}
    case.update(mode=mode, topic_line=topic_line, full_text_sha256=sha256(case["full_text"].encode("utf-8")),
                source=spec["source"])
    return case


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def new_root(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=False)
    (path / "reference").mkdir()
    for name in REFERENCE_FILES:
        shutil.copyfile(ROOT / "reference" / name, path / "reference" / name)
    return path


def isolate(mp: pytest.MonkeyPatch, root: Path) -> None:
    import t2pw.paths as paths

    mp.setattr(paths, "PROJECT_ROOT", root)
    mp.setattr(paths, "TMP_DIR", root / "tmp")
    for name, module in list(sys.modules.items()):
        if name.startswith("t2pw") and module is not None and module is not paths:
            for attr, value in (("PROJECT_ROOT", root), ("TMP_DIR", root / "tmp")):
                if hasattr(module, attr):
                    mp.setattr(module, attr, value)
    mp.chdir(root)


def checkout_state() -> Dict[str, Any]:
    """(size, mtime_ns) of the checkout files a leaky run would write. Must not move during any arm."""

    out = {}
    for rel in ("data/id_mapping_cache.json", "data/enrichment_cache.json", "outputs/pathway.pwml",
                "out/enrichment_dump.json", "tmp/draft_graph.json"):
        p = ROOT / rel
        out[rel] = (p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else None
    return out


def export_verdict(result: Dict[str, Any]) -> Dict[str, Any]:
    """What ``run_pwml_export`` decided, path-free: ok, error, and the required-field gate's findings."""

    gate = result.get("required_gate_report") if isinstance(result.get("required_gate_report"), dict) else {}
    return {"ok": result.get("ok"), "error": result.get("error"), "issues": result.get("issues"),
            "required_gate_errors": gate.get("errors"), "required_gate_warnings": gate.get("warnings")}


def _pwml_files(root: Path) -> Dict[str, str]:
    return {p.name: sha256(p.read_bytes()) for p in sorted((root / "outputs").glob("*.pwml"))}


def run_app_arm(root: Path, cassette: llm_replay.Cassette, timeout: float, case: Dict[str, Any],
                freeze: bool = True) -> Dict[str, Any]:
    from streamlit.testing.v1 import AppTest

    from t2pw.batch import driver
    from t2pw.pipeline.gate_reports import CANONICAL_PAYLOAD_KEY

    new_root(root)
    captured: Dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as mp:
        cassette.install(mp)
        isolate(mp, root)
        # Replay only: a recording keeps the real clock (its stamps are the live times).
        captured["frozen_bindings"] = freeze_clock(mp) if freeze and cassette.mode == "replay" else 0
        real_from_file = AppTest.from_file

        def from_file(*a: Any, **k: Any) -> Any:
            captured["at"] = real_from_file(*a, **k)
            captured["at"].session_state[AUDIT_TIMEOUT_KEY] = AUDIT_TIMEOUT_SECONDS  # see AUDIT_TIMEOUT_SECONDS
            return captured["at"]

        captured["root"] = root
        captured["spied"] = install_spies(mp, captured)
        mp.setattr(AppTest, "from_file", from_file)
        started = time.monotonic()
        paper = {name: case[name] for name in CASE_FIELDS}
        outcome = driver.run_one(paper, case["mode"], timeout=timeout)
        seconds = time.monotonic() - started
    at = captured.get("at")
    artifacts = driver._safe_dict(driver._ss(at, "post_pipeline_artifacts")) if at is not None else {}
    pwml_result = driver._safe_dict(driver._ss(at, "pwml_export_result")) if at is not None else {}
    return {
        "outcome": {"status": outcome.status, "failure_kind": outcome.failure_kind, "stage": outcome.stage,
                    "message": outcome.message, "detail": (outcome.detail or "")[:4000]},
        "outcome_row": {"counts": outcome.counts, "issue_codes": outcome.issue_codes, "warnings": outcome.warnings,
                        "release_status": driver._release_status_row(outcome.release_status),
                        "pwml_artifact": outcome.pwml_artifact, "artifacts": sorted(outcome.artifacts)},
        "seconds": round(seconds, 1),
        "canonical_payload_sha256": artifacts.get("canonical_payload_sha256"),
        "canonical_payload": deepcopy(artifacts.get(CANONICAL_PAYLOAD_KEY)),
        "xml": driver._xml_bytes(pwml_result),
        "pwml_files": _pwml_files(root),
        "export_verdict": export_verdict(pwml_result),
        "stage2_payload": deepcopy(driver._ss(at, "final_payload")) if at is not None else None,
        "published": {key: deepcopy(driver._ss(at, key)) for key in PUBLISHED_KEYS} if at is not None else {},
        "pathway_context": deepcopy(driver._ss(at, "pathway_context")) if at is not None else None,
        "post_call": captured.get("post_call"),
        "export_call": captured.get("export_call"),
        "snapshot": captured.get("snapshot"),
        "misses": list(cassette.misses),
        "refused": list(cassette.refused),
        "unused": cassette.unused() if cassette.mode == "replay" else [],
        "frozen_bindings": captured["frozen_bindings"],
        "spied": captured["spied"],
    }


def run_service_arm(app: Dict[str, Any], root: Path, cassette: llm_replay.Cassette,
                    case: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The whole case on the service, from the case's text (R3d): ``run_extraction``, then the post-pipeline
    and the export, called directly on the service modules, as the app does.

    ``run_extraction`` gets the request the app's form makes for this case: the batch driver's text, focus,
    export mode and input mode, and every other setting read off the real form's widgets (the app is loaded,
    never submitted). The post-pipeline and the export get the settings the app handed them
    (``app["post_call"]`` / ``app["export_call"]``), except what the run itself produced, which comes from
    the service's own ``state``, where the app's handlers read it from session state.

    TODO(R5): call ``run_pathway(PathwayRequest(...))`` and compare its ``PathwayResult`` (PWML path bytes,
    canonical hash) to the app arm the same way.
    """

    from streamlit.testing.v1 import AppTest

    from t2pw.batch import driver
    from t2pw.pipeline.gate_reports import CANONICAL_PAYLOAD_KEY
    from t2pw.service.export import run_export
    from t2pw.service.extraction import ExtractionRequest, run_extraction
    from t2pw.service.post_run import PostRunRequest, run_post_pipeline
    from t2pw.service.reporter import LoggingReporter

    def failed(error: str, started: Optional[float] = None) -> Dict[str, Any]:
        return {"seconds": round(time.monotonic() - started, 1) if started else 0.0, "ok": False, "error": error,
                "canonical_payload_sha256": None, "canonical_payload": None, "xml": b"", "pwml_files": {},
                "export_verdict": None, "misses": list(cassette.misses), "refused": list(cassette.refused),
                "unused": cassette.unused(), "published": {}}

    if app["post_call"] is None:  # no settings to run with; the test reports the app arm's own failure
        return failed("the app arm never reached the post-pipeline")
    new_root(root)
    case = load_fixture()["case"] if case is None else case
    paper = {name: case[name] for name in CASE_FIELDS}
    (post_args, post_kwargs) = deepcopy(app["post_call"])
    (export_args, export_kwargs) = deepcopy(app["export_call"]) if app["export_call"] else ((), {})
    with pytest.MonkeyPatch.context() as mp:
        cassette.install(mp)
        isolate(mp, root)
        frozen_bindings = freeze_clock(mp)
        # The form's settings, as the driver leaves them: load, choose the export and input modes, re-render.
        form = AppTest.from_file(str(driver.DEFAULT_APP_PATH), default_timeout=120).run()
        form.radio(key=driver.KEY_EXPORT_MODE).set_value(driver._resolve_mode(case["mode"])[1])
        form.radio(key=driver.KEY_INPUT_MODE).set_value(driver.INPUT_MODE_PASTE)
        form.run()
        widget = {w.label: w.value for kind in (form.checkbox, form.toggle, form.number_input, form.slider)
                  for w in kind}
        request = ExtractionRequest(
            text_entries=[driver._paper_text(paper)], pdfs=[], uses_pdf_input=False,
            input_mode=driver.INPUT_MODE_PASTE, pdf_page_range="", pdf_skip_refs=True, pdf_ocr=False,
            user_task_context=driver._extraction_focus(paper), export_mode=form.session_state["export_mode"],
            temperature=widget["LLM temperature"], run_inference=widget["Run inference/enrichment stage"],
            enable_chunking=widget["Enable automatic chunking for long inputs"],
            chunk_size=widget["Chunk size (approx. words)"], chunk_overlap=widget["Chunk overlap (words)"],
            extract_attempts=widget["Stage 1 auto-repair attempts"],
            infer_attempts=widget["Stage 2 auto-repair attempts"], infer_rounds=widget["Stage 2 QA rounds"],
            extract_tokens=widget["Stage 1 max tokens"], infer_tokens=widget["Stage 2 max tokens"],
            rag_incomplete_flag=widget.get("Multi-paper RAG (novel pathway from multiple papers)", False),
        )
        state: Dict[str, Any] = {}
        started = time.monotonic()
        extraction = run_extraction(request, reporter=LoggingReporter(), state=state)
        if extraction.failure is not None:
            return failed(f"run_extraction failed: {extraction.failure}", started)
        # R4c: the post-pipeline and the export are the SERVICE functions the app calls (``run_post_pipeline``,
        # ``run_export``), not a copy of their steps. The sidebar settings come from what the app handed
        # ``run_post_pipeline_sbml_artifacts`` / ``run_pwml_export``; the run's own reports, context and
        # payload come from ``state``, where the service put them. Spies on ``postpipeline`` record what
        # those two calls receive and how often.
        mine: Dict[str, Any] = {"root": root}
        install_spies(mp, mine)
        state["pwml_strict_db"] = post_kwargs["strict_db"]  # the strict-DB widget, read by both steps
        request_fields = dict(post_kwargs)
        post_request = PostRunRequest(
            final_payload=extraction.final_payload,
            mapping_cache_text=request_fields.pop("mapping_cache_path"),
            id_source_mode=request_fields.pop("id_source"),
            **{name: request_fields.pop(name) for name in (
                "use_llm_audit", "use_sbml_overwatch", "default_compartment", "db_host", "db_port", "db_user",
                "db_password", "db_schema", "audit_max_rounds", "audit_timeout_seconds", "audit_candidate_count",
                "use_example_retrieval", "example_index_path", "example_top_k", "use_gap_resolver",
                "use_llm_gap_resolver", "gap_resolver_max_items", "use_stoich_agent")},
        )
        post_run = run_post_pipeline(
            post_request, state=state, reporter=LoggingReporter(),
            # initialize_refinement_review_state's one write the export reads (the rest is display state)
            open_review=lambda payload, _report: state.__setitem__("refinement_working_json", deepcopy(payload)),
            render_issue_detail=lambda _detail: None,
            render_contract_failure=lambda _failure: None,
        )
        if post_run.failure is not None:  # the service's handler catches it too; reported by test (c)
            return failed(f"run_post_pipeline raised {type(post_run.failure).__name__}: "
                          f"{str(post_run.failure)[:300]}", started)
        artifacts = state.get("post_pipeline_artifacts") or {}
        canonical = deepcopy(artifacts.get(CANONICAL_PAYLOAD_KEY))  # before the export writes into the artifacts
        # As "Generate PWML": the export reads the page's PWML settings and the reviewed payload from ``state``
        # (the app's widgets, here the values the app handed ``run_pwml_export``); the reference model comes
        # from this root.
        result: Dict[str, Any] = {"error": "the app arm never reached the PWML export"}
        if app["export_call"]:
            state.update(
                pwml_name=export_kwargs["pathway_name"], pwml_description=export_kwargs["pathway_description"],
                pwml_subject=export_kwargs["pathway_subject"], pwml_width=export_kwargs["vis_width"],
                pwml_height=export_kwargs["vis_height"], pwml_bg=export_kwargs["background_color"],
                pwml_grounding=export_kwargs["grounding_dict"] is not None,
                pwml_grounding_dict=export_kwargs["grounding_dict"])
            result = run_export(state=state, reporter=LoggingReporter(), work_dir=root / "tmp", project_root=root)
        seconds = time.monotonic() - started
        # Stricter than before: each spied function ran exactly once, and the service handed it the settings the
        # app did (everything but what the run produced and what is bound to this arm's root).
        run_bound = {"qa_report", "reaction_summary", "rag_evidence_context", "pathway_context", "outputs_dir",
                     "state", "project_root", "ref_path", "quarantine_report", "quarantine_artifacts"}
        for name, key, (theirs_args, theirs_kwargs) in (
                ("run_post_pipeline_sbml_artifacts", "post_call", (post_args, post_kwargs)),
                ("run_pwml_export", "export_call", (export_args, export_kwargs))):
            if name == "run_pwml_export" and not app["export_call"]:
                continue
            if mine["counts"].get(name) != 1 or key not in mine:
                return failed(f"{name} ran {mine['counts'].get(name, 0)} times in the service arm, not once",
                              started)
            (args, kwargs) = mine[key]
            if args != theirs_args or {k: v for k, v in kwargs.items() if k not in run_bound} != {
                    k: v for k, v in theirs_kwargs.items() if k not in run_bound}:
                return failed(f"the service handed {name} different settings than the app", started)

    return {
        "seconds": round(seconds, 1),
        "ok": bool(result.get("ok")),
        "error": result.get("error"),
        "canonical_payload_sha256": artifacts.get("canonical_payload_sha256"),
        "canonical_payload": deepcopy(artifacts.get(CANONICAL_PAYLOAD_KEY)),
        "xml": driver._xml_bytes(result),
        "pwml_files": _pwml_files(root),
        "export_verdict": export_verdict(result),
        "misses": list(cassette.misses),
        "refused": list(cassette.refused),
        "unused": cassette.unused(),
        "frozen_bindings": frozen_bindings,
        "published": {key: deepcopy(state.get(key)) for key in PUBLISHED_KEYS},
    }


def run_pathway_arm(app: Dict[str, Any], root: Path, cassette: llm_replay.Cassette,
                    case: Dict[str, Any]) -> Dict[str, Any]:
    """The whole case through ``run_pathway(PathwayRequest(...))`` (R5). Its settings are the shared defaults, so
    the only override is the audit timeout the app arm also runs under (:data:`AUDIT_TIMEOUT_SECONDS`). The canonical
    payload is read from the ``final_mapped.json`` the run delivered, and the spies check what the pipeline got."""

    from t2pw.rag.eligibility import RequestedScope
    from t2pw.service import defaults
    from t2pw.service.pathway import PathwayRequest, run_pathway

    new_root(root)
    mine: Dict[str, Any] = {"root": root}
    with pytest.MonkeyPatch.context() as mp:
        cassette.install(mp)
        isolate(mp, root)
        frozen_bindings = freeze_clock(mp)
        mp.setattr(defaults, "AUDIT_TIMEOUT_SECONDS", AUDIT_TIMEOUT_SECONDS)
        install_spies(mp, mine)
        started = time.monotonic()
        result = run_pathway(PathwayRequest(
            texts=(case["full_text"],),
            scope=RequestedScope(requested_pathway=case["requested_pathway"],
                                 requested_organism=case["requested_organism"]),
            export_mode=case["mode"], out_dir=root / "job-out"))
        seconds = time.monotonic() - started
    delivered = {name: Path(path) for name, path in result.report_paths.items()}
    mapped = delivered.get("final_mapped.json")
    run_bound = {"qa_report", "reaction_summary", "rag_evidence_context", "pathway_context", "outputs_dir",
                 "state", "project_root", "ref_path", "quarantine_report", "quarantine_artifacts"}

    def settings(call: Any, skip: Any = ()) -> Any:
        return None if call is None else (call[0], {k: v for k, v in call[1].items() if k not in run_bound and k not in skip})

    def strict(call: Any) -> Any:
        return None if call is None else call[1].get("strict_db")

    return {
        "seconds": round(seconds, 1),
        "result": {"status": result.status, "stage": result.stage, "failure_kind": result.failure_kind,
                   "message": result.message, "warnings": result.warnings, "issue_codes": result.issue_codes,
                   "counts": result.counts,
                   "release_status": result.release_status.to_dict() if result.release_status else None,
                   "pwml_name": result.pwml_path.name if result.pwml_path else "",
                   "has_image": bool(result.image_path and result.image_path.is_file()),
                   "reports": sorted(delivered)},
        "canonical_payload": json.loads(mapped.read_text(encoding="utf-8")) if mapped else None,
        "xml": result.pwml_path.read_bytes() if result.pwml_path else b"",
        "pwml_files": _pwml_files(root),
        # F22: run_pathway drops PWML-only id rules (PO: PWML not a deliverable): strict_db is the one setting that differs.
        "same_post_settings": settings(mine.get("post_call"), ("strict_db",)) == settings(app.get("post_call"), ("strict_db",)),
        "same_export_settings": settings(mine.get("export_call"), ("strict_db",)) == settings(app.get("export_call"), ("strict_db",)),
        "strict_db": {"run_pathway": [strict(mine.get("post_call")), strict(mine.get("export_call"))],
                      "app": [strict(app.get("post_call")), strict(app.get("export_call"))]},
        "calls": mine.get("counts", {}),
        "misses": list(cassette.misses),
        "refused": list(cassette.refused),
        "unused": cassette.unused(),
        "frozen_bindings": frozen_bindings,
    }


def load_fixture(path: Path = FIXTURE) -> Dict[str, Any]:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def replay_env(mp: pytest.MonkeyPatch, fixture: Dict[str, Any]) -> None:
    """Pin the fixture's environment for replay. Must precede the first ``t2pw.llm.client`` import."""

    if "t2pw.llm.client" in sys.modules:
        raise RuntimeError("t2pw.llm.client is already imported: run the equivalence test in its own process")
    llm_replay.apply_env(mp, {**fixture["env"], **llm_replay.REPLAY_ONLY_ENV}, llm_replay.REPLAY_PLACEHOLDERS)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


#: A live run of this case outlasts one bounded foreground window (585 s): Stage 2 alone took longer
#: (R2.5 attempt 1). So a recording is made in SEGMENTS: each one is a fresh process and a fresh root that
#: replays everything the previous segment got (seconds) and goes live only beyond it. The fixture is
#: written only by the segment whose run completes, and holds exactly that run's answers.
MAX_SEGMENTS = 20


def record(env_file: Path, work: Path, timeout: float, spec: Dict[str, Any] = CASES["sour_taste_v2"]) -> int:
    """One segment of the live recording; writes the case's fixture if this segment's run reaches its end
    (a strict case: a PWML; a research case: a passing report, because research mode writes no PWML)."""

    from dotenv import dotenv_values

    if spec.get("hash_seed") and os.environ.get("PYTHONHASHSEED") != spec["hash_seed"]:
        print(f"refusing to record: this case needs PYTHONHASHSEED={spec['hash_seed']}")
        return 4
    segments = work / "segments"
    segments.mkdir(parents=True, exist_ok=True)
    done = sorted(segments.glob("seg-*.jsonl"))
    if len(done) >= MAX_SEGMENTS:
        print(f"segment cap ({MAX_SEGMENTS}) reached; not recording")
        return 3
    n = len(done) + 1
    prior = llm_replay.Cassette("replay", llm_replay.load_transcript(done[-1])) if done else None
    values = dotenv_values(env_file)
    secrets = {k: str(v) for k, v in values.items() if k in llm_replay.SECRET_ENV and v}
    pinned = {**llm_replay.pinned_env_from(values), **spec.get("env", {})}
    mp = pytest.MonkeyPatch()
    try:
        llm_replay.apply_env(mp, pinned, secrets)
        cassette = llm_replay.Cassette("record", redact=secrets.values(), prior=prior,
                                       sink=segments / f"seg-{n:02d}.jsonl")
        before = checkout_state()
        print(f"segment {n}: prior answers {prior.counts() if prior else {}}", flush=True)
        case_file = work / "case.json"
        if not case_file.exists():  # fetched once, then reused verbatim by every later segment
            case_file.write_text(json.dumps(fetch_case(work / "fetch_cache", spec), ensure_ascii=False), encoding="utf-8")
        case = json.loads(case_file.read_text(encoding="utf-8"))
        print(f"case {case['paper_id']}: {len(case['full_text'])} chars, sha256 {case['full_text_sha256'][:16]}", flush=True)
        app = run_app_arm(work / f"record-{n:02d}", cassette, timeout, case)
        assert checkout_state() == before, "the recording run wrote into the checkout"
    finally:
        mp.undo()
    summary = {k: app[k] for k in ("outcome", "seconds", "canonical_payload_sha256", "pwml_files", "export_verdict")}
    summary.update(pwml_sha256=sha256(app["xml"]) if app["xml"] else None, pwml_bytes=len(app["xml"]),
                   counts=cassette.counts(), live_llm_errors=cassette.live_llm_errors, segment=n,
                   served_from_prior=len(prior._served) if prior else 0)
    print(json.dumps(summary, indent=1))
    if app["outcome"]["status"] != "pass" or (case["mode"] == MODE and not app["xml"]):
        print("NOT WRITING THE FIXTURE: the run did not reach its export step")
        return 2
    if case["mode"] != MODE:  # R26: the live payload the replay is compared against
        summary["canonical_payload"] = app["canonical_payload"]
    write_fixture(cassette.entries, pinned, secrets, summary, case,
                  {"tree_head": _git("rev-parse", "HEAD"),
                   "tree_dirty": bool(_git("status", "--porcelain", "--", "src", "tests/equivalence")),
                   "hash_seed": os.environ.get("PYTHONHASHSEED")},
                  path=spec["fixture"])
    return 0


def write_fixture(entries: Dict[str, Any], pinned: Dict[str, str], secrets: Dict[str, str],
                  summary: Dict[str, Any], case: Dict[str, Any], provenance: Dict[str, Any],
                  path: Path = FIXTURE) -> None:
    models = sorted({row["response"].get("model") for row in entries["llm"]})
    fixture = {
        "schema": 1,
        "case": case,
        "audit_timeout_seconds": AUDIT_TIMEOUT_SECONDS,
        "env": pinned,
        "keying": llm_replay.KEYING,
        "recorded": {**summary, **provenance, "models": models, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        "entries": entries,
    }
    text = json.dumps(fixture, indent=1, sort_keys=True, ensure_ascii=False)
    llm_replay.assert_no_secret_values(text, secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    print(f"wrote {path} ({path.stat().st_size} bytes gz, {len(text)} bytes json)")


def replay_pathway(spec: Dict[str, Any], base: Path, out: Path) -> int:
    """App once and ``run_pathway`` once, for a case that needs a fixed hash seed (R5); see :func:`replay_arms`."""

    if os.environ.get("PYTHONHASHSEED") != spec["hash_seed"]:
        print(f"refusing to replay: this case needs PYTHONHASHSEED={spec['hash_seed']}")
        return 4
    fixture = load_fixture(spec["fixture"])
    mp = pytest.MonkeyPatch()
    try:
        replay_env(mp, fixture)
        app = run_app_arm(base / "app", llm_replay.Cassette("replay", fixture["entries"]), 240.0, fixture["case"])
        pathway = run_pathway_arm(app, base / "pathway", llm_replay.Cassette("replay", fixture["entries"]), fixture["case"])
    finally:
        mp.undo()
    keep = ("outcome", "outcome_row", "canonical_payload", "misses", "refused", "unused")
    row = {"app": {k: app.get(k) for k in keep}, "pathway": {k: v for k, v in pathway.items() if k != "xml"}}
    row["app"]["xml_bytes"], row["pathway"]["xml_bytes"] = len(app["xml"]), len(pathway["xml"])
    out.write_text(json.dumps(row, ensure_ascii=False, default=str), encoding="utf-8")
    return 0


def replay_arms(spec: Dict[str, Any], base: Path, out: Path) -> int:
    """Replay app, app and service for a case that needs a fixed hash seed; write the comparable parts as JSON.

    The seed is read when the interpreter starts, so a test cannot set it for itself: it runs this in a child
    process (``harness.py replay``). Being a fresh process also satisfies :func:`replay_env`, so the test that
    calls this has no need to run alone."""

    if os.environ.get("PYTHONHASHSEED") != spec["hash_seed"]:
        print(f"refusing to replay: this case needs PYTHONHASHSEED={spec['hash_seed']}")
        return 4
    fixture = load_fixture(spec["fixture"])
    case = fixture["case"]
    mp = pytest.MonkeyPatch()
    try:
        replay_env(mp, fixture)
        arms = {"app1": run_app_arm(base / "app1", llm_replay.Cassette("replay", fixture["entries"]), 240.0, case),
                "app2": run_app_arm(base / "app2", llm_replay.Cassette("replay", fixture["entries"]), 240.0, case)}
        arms["service"] = run_service_arm(arms["app1"], base / "service",
                                          llm_replay.Cassette("replay", fixture["entries"]), case=case)
    finally:
        mp.undo()
    keep = ("outcome", "canonical_payload_sha256", "canonical_payload", "published", "misses", "refused", "unused",
            "pwml_files", "error")
    result = {name: {**{k: arm.get(k) for k in keep}, "xml_bytes": len(arm["xml"])} for name, arm in arms.items()}
    result["app1"].update(post_export_mode=(arms["app1"]["post_call"] or (None, {}))[1].get("export_mode"),
                          export_called=bool(arms["app1"]["export_call"]))
    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


def assemble(env_file: Path, transcript: Path, live_log: Path, recorded_head: str) -> int:
    """Write the fixture from a COMPLETED segment's transcript, without any live call: for a completed run
    that did not reach a PWML (R2.5 attempt 2), so the harness can still pin what that case does.

    The summary is the one the live segment printed to ``live_log``; the replay test then checks the fixture
    reproduces it. ``recorded_head`` is the commit the wrapper reported for that segment."""

    from dotenv import dotenv_values

    text = live_log.read_text(encoding="utf-8", errors="replace")
    start = text.index('{\n "outcome"')
    summary = json.loads(text[start:text.index("\nNOT WRITING", start)])
    values = dotenv_values(env_file)
    secrets = {k: str(v) for k, v in values.items() if k in llm_replay.SECRET_ENV and v}
    entries = llm_replay.load_transcript(transcript)
    assert {k: len(v) for k, v in entries.items()} == summary["counts"], "transcript and live summary disagree"
    case = json.loads((transcript.parent.parent / "case.json").read_text(encoding="utf-8"))
    write_fixture(entries, llm_replay.pinned_env_from(values), secrets, summary, case,
                  {"tree_head": recorded_head, "tree_dirty": False,
                   "assembled_from": f"{transcript.parent.parent.name}/{transcript.parent.name}/{transcript.name}"})
    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--env-file", type=Path, required=True)
    rec.add_argument("--work", type=Path, required=True)
    rec.add_argument("--timeout", type=float, default=3600.0, help="driver budget; the wrapper bounds wall time")
    rec.add_argument("--case", choices=sorted(CASES), default="sour_taste_v2")
    asm = sub.add_parser("assemble")
    asm.add_argument("--env-file", type=Path, required=True)
    asm.add_argument("--transcript", type=Path, required=True)
    asm.add_argument("--live-log", type=Path, required=True)
    asm.add_argument("--recorded-head", required=True)
    rep = sub.add_parser("replay")
    rep.add_argument("--case", choices=sorted(CASES), required=True)
    rep.add_argument("--base", type=Path, required=True)
    rep.add_argument("--out", type=Path, required=True)
    pw = sub.add_parser("replay-pathway")
    pw.add_argument("--case", choices=sorted(CASES), required=True)
    pw.add_argument("--base", type=Path, required=True)
    pw.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "replay-pathway":
        return replay_pathway(CASES[args.case], args.base, args.out)
    if args.cmd == "replay":
        return replay_arms(CASES[args.case], args.base, args.out)
    if args.cmd == "assemble":
        return assemble(args.env_file, args.transcript, args.live_log, args.recorded_head)
    return record(args.env_file, args.work, args.timeout, CASES[args.case])


if __name__ == "__main__":
    sys.exit(main())
