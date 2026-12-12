"""On-demand generation (docs/vision/PLAN.md section 2.3): every format from ONE scoped view.

``generate(big, scope, fmt)`` builds ``view(big, scope)`` once. PWML is exported with the production path the
replays use (``service.postpipeline.run_pwml_export``, layout v2, offline); the PWML IR that export returns is
what the SBGN coordinates use. The SVG/HTML diagram is drawn from the kept payload (``drawing_model``), and SBML draws its
places from the same location model (``vision.locations``). The SBML also carries that same drawing's coordinates as Layout v1 +
Render v1 (VIS-37 phase 2; ``_geometry``). Pure over its inputs: no DB, no network, no LLM.

    python -m t2pw.vision.generate <run_dir | big_payload.json> --scope paper|default|full|hops:N --fmt pwml --out f
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from t2pw.vision.refusal import pwml_only_refusal
from t2pw.vision.view import DEFAULT, FULL, PAPER_ONLY, ScopeSpec, view

FORMATS = ("pwml", "sbml", "sbgn", "kgml", "svg", "html", "json")
_REF_NAMES = ("PW000001.pwml", "PW012926.pwml")  # structure reference the PWML writer learns its skeleton from
_DB_ENV = tuple("PATHBANK_DB_" + k for k in ("HOST", "PORT", "USER", "PASSWORD", "SCHEMA",
                                              "CONNECT_TIMEOUT", "READ_TIMEOUT", "WRITE_TIMEOUT"))
_MEMO: Dict[str, Tuple[Optional[bytes], dict, Optional[str]]] = {}  # export key -> (pwml bytes, ir, error); newest 4
_KEPT: Dict[str, Dict[str, Any]] = {}  # export key -> the quarantine-kept payload; newest 4


class GenerateError(RuntimeError):
    """The PWML export refused or failed for this view, or the quarantine refused the whole view (the message is the
    export's own)."""


def parse_scope(text: str) -> ScopeSpec:
    t = (text or "default").strip().lower()
    if t in ("paper", "paper_only"):
        return PAPER_ONLY
    if t == "default":
        return DEFAULT
    if t == "full":
        return FULL
    if t.startswith("hops:") and t[5:].isdigit():
        return ScopeSpec(False, int(t[5:]))
    raise ValueError("scope must be paper, default, full or hops:N, got %r" % text)


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def export_options_from_run(run_dir) -> Dict[str, Any]:
    """The export controls a stored run was taken under (strict_db, export mode, Stage-0 context), read the way the
    replay harness reads them. Without a quarantine report: the exporter's defaults."""
    p = Path(run_dir) / "quarantine_report.json"
    if not p.exists():
        return {}
    qr = json.loads(p.read_text(encoding="utf-8"))
    di = qr.get("decision_inputs") or {}
    terms = list(dict.fromkeys(list(di.get("requested_core") or []) + list(di.get("pathway_context_core") or [])))
    opts: Dict[str, Any] = {"strict_db": bool(qr.get("strict_db", True))}
    if di.get("export_mode"):
        opts["export_mode"] = di["export_mode"]
    if terms:
        opts["pathway_context"] = {"key_compounds": terms}
    return opts


@contextlib.contextmanager
def _offline():
    """No PathBank DB and no live curator for the duration of an export. Blank (not delete) the DB variables so a
    later ``.env`` load cannot refill them (load_dotenv override=False keeps what is already set)."""
    keep = {k: os.environ.get(k) for k in _DB_ENV + ("T2PW_OFFLINE_CURATOR",)}
    try:
        for k in _DB_ENV:
            os.environ[k] = ""
        os.environ["T2PW_OFFLINE_CURATOR"] = "1"
        yield
    finally:  # ponytail: process-wide env swap, not thread-safe; a threaded server would serialise generate()
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _reference() -> Path:
    import t2pw
    root = Path(t2pw.__file__).resolve().parents[2]
    for n in _REF_NAMES:
        if (root / "reference" / n).exists():
            return root / "reference" / n
    raise GenerateError("no reference PWML under %s" % (root / "reference"))


def _env(offline: bool):
    return _offline() if offline else contextlib.nullcontext()


def _export_pwml(v: Dict[str, Any], opts: Dict[str, Any], offline: bool = True) -> Tuple[Optional[bytes], dict, Optional[str]]:
    """(pwml bytes, pwml IR, error). The same call the replays make: run_pwml_export on a temp project root."""
    from t2pw.pipeline.export_mode import DEFAULT_EXPORT_MODE, coerce_mode
    from t2pw.service import postpipeline
    ref = _reference()
    with tempfile.TemporaryDirectory(prefix="t2pw-gen-") as td, _env(offline):
        res = postpipeline.run_pwml_export(
            v, opts.get("pathway_name", "Generated Pathway"), "", "Metabolic", Path(td), ref, 3200, 1400, "#FFFFFF",
            None, bool(opts.get("strict_db", True)), None, None, opts.get("pathway_context"),
            coerce_mode(opts.get("export_mode", DEFAULT_EXPORT_MODE)))
    if res.get("ok") and res.get("xml_bytes"):
        return res["xml_bytes"], res.get("pwml_ir") or {}, None
    return None, res.get("pwml_ir") or {}, str(res.get("error") or "PWML export failed")


def _pwml_view(v: Dict[str, Any]) -> Dict[str, Any]:
    """``v`` as the PWML export sees it: without the keys only the output path reads (``payload.OUTPUT_KEYS``), so the PWML of a
    payload is the same with or without the rows ``recover_for_output`` carried."""
    from t2pw.vision.payload import OUTPUT_KEYS
    return {k: x for k, x in v.items() if k not in OUTPUT_KEYS} if any(k in v for k in OUTPUT_KEYS) else v


def _paper_recovered(v: Dict[str, Any]) -> Dict[str, Any]:
    """The paper-only scope's own rule (``view._paper_only``) for the recovered rows: a step stays only with a ``paper`` provenance
    record, the entities and places only when a kept step or actor names them."""
    from t2pw.vision.payload import _row_names, norm, refs, row_provenance
    rec = v.get("output_recovered")
    if not rec:
        return v
    procs = {b: [r for r in rows if any(x["kind"] == "paper" for x in row_provenance(r, {}, "paper"))] for b, rows in (rec.get("processes") or {}).items()}
    procs = {b: rows for b, rows in procs.items() if rows}
    need = {norm(n) for b, rows in procs.items() for r in rows for n in refs("processes." + b, r)[0]} | {
        norm(a["actor"]["entity"]) for a in rec.get("actors") or []
        if sum(isinstance(r, dict) and norm(r.get("name")) == norm(a["step"]) for r in (v.get("processes") or {}).get(a["bucket"]) or []) == 1}  # only on a step this view has
    ents = {b: [r for r in rows if set(_row_names(r)) & need] for b, rows in (rec.get("entities") or {}).items()}
    ents = {b: rows for b, rows in ents.items() if rows}
    kept = {n for rows in ents.values() for r in rows for n in _row_names(r)}
    els = {k: [r for r in rows if refs("element_locations." + k, r)[0] and norm(refs("element_locations." + k, r)[0][0]) in kept] for k, rows in (rec.get("element_locations") or {}).items()}
    new = {k: x for k, x in (("processes", procs), ("entities", ents), ("element_locations", {k: r for k, r in els.items() if r}), ("notes", rec.get("notes")),
                              ("actors", rec.get("actors"))) if x}
    return {**{k: x for k, x in v.items() if k != "output_recovered"}, **({"output_recovered": new} if new else {})}


_WRAPPER = "single_protein_pathwhiz_wrapper"


def _merge_recovered(v: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``v`` with the rows of ``v["output_recovered"]`` appended where the payload does not already have them."""
    from t2pw.vision.payload import _row_names, norm, signature
    w = copy.deepcopy(v)
    rec = w.pop("output_recovered", None) or {}
    for a in rec.get("actors") or []:  # an actor a PathWhiz identity rule took off a step, back on that one step
        rows = [r for r in (w.get("processes") or {}).get(a["bucket"]) or [] if isinstance(r, dict) and norm(r.get("name")) == norm(a["step"])]
        if len(rows) == 1:
            lst = rows[0].setdefault(a["field"], [])
            if not any(isinstance(x, dict) and norm(x.get("entity")) == norm(a["actor"]["entity"]) for x in lst):
                lst.append(copy.deepcopy(a["actor"]))
        else:  # the step is not in this view, or its name is not unique: the protein is listed, not lost
            listed = w.setdefault("mentioned_not_placed", [])
            if not any(isinstance(e, dict) and norm(e.get("name")) == norm(a["actor"]["entity"]) for e in listed):
                listed.append({"name": a["actor"]["entity"], "entity_type": "protein", "source": "output_recovered",
                               "reason": "removed from step '%s'; the step is not in this view or its name is not unique" % a["step"],
                               **({"evidence": a["actor"]["evidence"]} if a["actor"].get("evidence") else {})})
    for section in ("entities", "processes", "element_locations"):
        for kind, rows in (rec.get(section) or {}).items():
            mine = w.setdefault(section, {}).setdefault(kind, [])
            path = "%s.%s" % (section, kind)
            for row in rows:
                same = (lambda x: set(_row_names(row)) & set(_row_names(x))) if section == "entities" \
                    else (lambda x: signature(path, row) == signature(path, x))
                if not any(same(x) for x in mine if isinstance(x, dict)):
                    mine.append(row)
    return w


def _single_proteins(p: Dict[str, Any]) -> None:
    """In place: a complex row marked ``single_protein_pathwhiz_wrapper`` is the protein it wraps, under the protein's own name
    (OQ-20). Every reference to the wrapper, in steps, regulation links, other complexes and places, names the protein; the
    PathBank "Unknown" placeholder is never kept (a wrapper over it becomes a protein of the wrapper's functional name, marked
    ``no_database_id``). ``p`` is already a copy: the payload row PWML reads is not changed."""
    from t2pw.clean_model.builder import _is_sentinel
    from t2pw.vision.payload import iter_sections, norm, refs
    ents = p.get("entities") if isinstance(p.get("entities"), dict) else {}
    proteins, cxs = ents.setdefault("proteins", []), ents.get("protein_complexes") or []
    rename: Dict[str, str] = {}
    for c in [c for c in cxs if isinstance(c, dict) and c.get("generation_reason") == _WRAPPER and len(c.get("components") or []) == 1]:
        comp = c["components"][0]
        cname = comp.get("name") if isinstance(comp, dict) else comp
        prow = next((r for r in proteins if isinstance(r, dict) and norm(r.get("name")) == norm(cname) and not _is_sentinel(r)), None)
        if prow is None:  # the wrapper wraps the "Unknown" placeholder: the protein is named as the wrapper names its function
            meta = c.get("mapping_meta") if isinstance(c.get("mapping_meta"), dict) else {}
            pname = meta.get("functional_enzyme_name") or re.sub(r"\s+complex$", "", str(c.get("name") or ""), flags=re.I)
            prow = next((r for r in proteins if isinstance(r, dict) and norm(r.get("name")) == norm(pname) and not _is_sentinel(r)), None)
            if prow is None:
                org = meta.get("target_organism") if meta.get("cross_species_placeholder") else None
                prow = {"name": pname, "class": "protein", "provenance": c.get("provenance") or "extracted",
                        "provenance_lineage": copy.deepcopy(c.get("provenance_lineage") or []), "unwrapped_from": c.get("name"),
                        **({"species": org, "organism": org} if org else
                           {k: c[k] for k in ("species", "organism", "species_id", "pathbank_species_id") if k in c})}
                proteins.append(prow)
        rename[norm(c.get("name"))] = prow["name"]
    if rename:
        ents["protein_complexes"] = [c for c in cxs if not (isinstance(c, dict) and norm(c.get("name")) in rename)]
        fn = lambda s: rename.get(norm(s), s)  # noqa: E731
        for section, rows in list(iter_sections(p)):
            rows[:] = [refs(section, r, rename=fn)[2] for r in rows]
        for row in (p.get("processes") or {}).values():
            for r in row if isinstance(row, list) else []:
                for f in ("enzymes", "modifiers", "transporters"):
                    for a in r.get(f) or []:
                        if isinstance(a, dict) and a.get("entity_type") == "protein_complex" and norm(a.get("entity") or a.get("protein")) in {norm(x) for x in rename.values()}:
                            a["entity_type"] = "protein"
        els = p.get("element_locations") if isinstance(p.get("element_locations"), dict) else {}
        for r in els.pop("protein_complex_locations", None) or []:
            name = fn(r.get("protein_complex"))
            if name in rename.values():
                if not any(x.get("protein") == name and x.get("biological_state") == r.get("biological_state") for x in els.get("protein_locations") or []):
                    els.setdefault("protein_locations", []).append({**{k: x for k, x in r.items() if k != "protein_complex"}, "protein": name})
            else:
                els.setdefault("protein_complex_locations", []).append(r)
    # the Unknown placeholder: no row, no member, no place, no actor
    for section, rows in list(iter_sections(p)):
        if section.startswith("entities."):
            rows[:] = [r for r in rows if not (isinstance(r, dict) and _is_sentinel(r))]
    for c in ents.get("protein_complexes") or []:
        if isinstance(c, dict) and isinstance(c.get("components"), list):
            c["components"] = [x for x in c["components"] if not _is_sentinel(x if isinstance(x, dict) else {"name": x})]


def _has_id(kind: str, r: Dict[str, Any]) -> bool:
    """The one definition of "has a ChEBI id" (molecule) / "has a UniProt id" (protein): a well-formed id (the SBML's own normaliser) in
    the row's ``chebi_id`` / ``uniprot`` field or in its ``mapped_ids``, and for a molecule not refused by the PWML writer's compound
    guard (VIS-17: that ChEBI is another compound's, the SBML writes no identifier for it). A DrugBank id, "n/a", "Unknown" is no id.
    Known gap, none in the 13 study payloads (every real row carries the row field too): the SBML reads only the row field, so a row with
    the id in ``mapped_ids`` alone is not flagged and the SBML writes no identifier for it."""
    from t2pw.clean_model.export.sbml import IDTYPES
    key = "chebi" if kind == "compound" else "uniprot"
    mi = r.get("mapped_ids") if isinstance(r.get("mapped_ids"), dict) else {}
    for v in (r.get("chebi_id" if kind == "compound" else "uniprot"), mi.get(key)):
        if v in (None, "", 0, "0"):
            continue
        norm = IDTYPES[key][1](str(v))
        if not norm or norm == "CHEBI:0":
            continue
        if kind == "compound":
            from t2pw.pwml.compound_id_guards import compound_id_guard
            if compound_id_guard(r).drops("chebi", v):
                continue
        return True
    return False


def _mark_no_database_id(p: Dict[str, Any]) -> None:
    """In place: ``no_database_id`` on every protein with no UniProt id, every compound with no ChEBI id (``_has_id``) and every
    nucleic acid that carries no identifier field, so the drawing (a mark) and the SBML (``t2pw:noDatabaseId``) can say so. One field,
    decided here once, per drawn molecule: the rows the drawing folds into one node (``drawing_model.from_payload``'s own report:
    ``merged_named_rows``, ``merged_by_id``, ``merged_by_synonym``; so a protein is never grouped by synonym, a compound pair whose ids
    conflict stays two) are flagged only when NO row of the group has the id. Output-only, like the rest of ``_kept``: the PWML
    export never sees it."""
    from t2pw.vision.drawing_model import from_payload
    ents = p.get("entities") or {}
    rep = from_payload(p, "")[1]
    up: Dict[str, str] = {}

    def find(x: str) -> str:
        while up.get(x, x) != x:
            up[x] = up.get(up[x], up[x])
            x = up[x]
        return x
    for g in rep["merged_named_rows"]:
        for f in g["folded"]:
            up[find(f)] = find(g["kept"])
    for g in rep["merged_by_id"] + rep["merged_by_synonym"]:
        up[find(g["merged_pointer"])] = find(g["kept_pointer"])
    for bucket, kind in (("compounds", "compound"), ("proteins", "protein")):
        rows = ents.get(bucket) or []
        ptr = lambda i: "/entities/%s/%d" % (bucket, i)  # noqa: E731
        has = {find(ptr(i)) for i, r in enumerate(rows) if isinstance(r, dict) and _has_id(kind, r)}
        for i, r in enumerate(rows):
            if isinstance(r, dict) and find(ptr(i)) not in has:
                r["no_database_id"] = True
    for r in ents.get("nucleic_acids") or []:
        if isinstance(r, dict) and not any(v for k, v in r.items() if k == "mapped_ids" or (k.endswith("_id") and "species" not in k and "taxonomy" not in k)):
            r["no_database_id"] = True


def _not_placed(p: Dict[str, Any]) -> None:
    """In place: ``mentioned_not_placed`` is the entities the paper names that no step in this payload uses (the list the run
    carried, minus the names that are placed now). They are never drawn as nodes."""
    from t2pw.vision.payload import norm, refs
    used = {norm(n) for k, rows in (p.get("processes") or {}).items() if isinstance(rows, list) for r in rows for n in refs("processes." + k, r)[0]}
    for c in (p.get("entities") or {}).get("protein_complexes") or []:
        used |= {norm(x.get("name") if isinstance(x, dict) else x) for x in (c.get("components") or [])} if isinstance(c, dict) else set()
    keep = [e for e in p.get("mentioned_not_placed") or [] if isinstance(e, dict) and norm(e.get("name")) not in used]
    if keep:
        p["mentioned_not_placed"] = keep
    else:
        p.pop("mentioned_not_placed", None)


# F6 (review B1): checks inside the PWML export's required-field gate and strict quarantine that judge the PAYLOAD, not the PathWhiz file.
# generate() lets a PWML-only refusal through (refusal.PWML_ONLY), so these are re-run here on the payload that is drawn, on both routes.
NO_SUPPORT_REASON = ("No step of this pathway has support in the paper or in the literature found for it, so no drawing and no SBML file "
                     "are made for it (no_defensible_reaction_support).")
CONTENT_GATE_CODES = frozenset({"compound_missing_name", "protein_missing_name", "reaction_missing_left_participants",
                                "reaction_missing_right_participants", "enzyme_reference_not_found"})
# F6 (review 2, B2): the gate raises enzyme_reference_not_found also for an enzyme that IS in the payload but typed protein where
# the step says complex (or the reverse), a PathWhiz typing rule; only a name in no entity bucket is dangling.
PWML_NO_SUPPORT_REASON = ("The steps this file would keep have no support in the paper or in the literature found for it, so this file is not made "
                          "(no_defensible_reaction_support). The drawing and the SBML file are made from the steps that do have support.")


def _refuse_content(p: Dict[str, Any], support: bool = True, pwml: bool = False) -> None:
    """Raise GenerateError when the payload fails a content check of the required-field gate (strict_db off, so identifier checks
    do not count): no step with support (PRODUCT_CONTRACT 2), a nameless entity, a step with an empty side, a dangling enzyme.
    ``pwml``: the payload is what the PWML export keeps (SBGN, KGML), so a refusal speaks of that file only."""
    from t2pw.pipeline.reaction_support import reaction_support_issue
    from t2pw.pwml.ir import ENTITY_BUCKETS, _canonical, _norm, validate_required_pwml_contract
    if support and reaction_support_issue(p) is not None:
        raise GenerateError(PWML_NO_SUPPORT_REASON if pwml else NO_SUPPORT_REASON)
    names = {_norm(_canonical(e.get("name"))) for b in ENTITY_BUCKETS.values() for e in (p.get("entities") or {}).get(b) or [] if isinstance(e, dict)}
    codes = sorted({e.get("code") for e in validate_required_pwml_contract(p, strict_db=False).get("errors", [])
                    if e.get("code") in CONTENT_GATE_CODES and not (e.get("code") == "enzyme_reference_not_found" and _norm(e.get("enzyme_name")) in names)})
    if codes:
        raise GenerateError("The pathway data fails a content check (%s), so no %s are made for it." % (
            ", ".join(codes), "SBGN or KGML file" if pwml else "drawing and no SBML file"))


def _kept(v: Dict[str, Any], opts: Dict[str, Any], offline: bool = True) -> Dict[str, Any]:
    """The payload the drawing and the SBML are built from, under the OUTPUT rules (OQ-20), not the PathWhiz format rules.

    The same quarantine as the PWML export (``quarantine_and_close``: rows the paper contradicts, rows out of scope, a step with
    an empty side, a graph that does not close) with ``strict_db=False``: a protein with no database identifier stays, with the
    steps it catalyses or carries and the regulation links it takes part in. Rows the freeze took out for that reason only are
    merged back first (``output_recovered``). Then each generated single-protein wrapper is its protein, the "Unknown"
    placeholder is dropped, a protein with no identifier is marked ``no_database_id``, and ``mentioned_not_placed`` is what the
    paper names and no step uses. Research mode was not used: it applies no decision at all, so it would also keep the rows
    this still removes. Raises GenerateError when the boundary refuses the whole view. ``v`` is not mutated."""
    from t2pw.pipeline.export_mode import DEFAULT_EXPORT_MODE, coerce_mode
    from t2pw.pipeline.strict_quarantine import quarantine_and_close
    w = _merge_recovered(v)
    with _env(offline):
        r = quarantine_and_close(w, strict_db=False, pathway_context=opts.get("pathway_context"),
                                 mode=coerce_mode(opts.get("export_mode", DEFAULT_EXPORT_MODE)))
    if not r.ok:
        raise GenerateError("quarantine boundary refused the view: " + "; ".join(r.refusal_reasons))
    p = r.payload
    _refuse_content(p)
    _single_proteins(p)
    _mark_no_database_id(p)
    _not_placed(p)
    return p


def _kept_pwml(v: Dict[str, Any], opts: Dict[str, Any], offline: bool = True) -> Dict[str, Any]:
    """The graph the PWML export keeps: the strict quarantine decision ``run_pwml_export`` takes first, with the same
    controls (strict_db, export mode, Stage-0 context). SBGN and KGML are built from this (SBGN takes its coordinates from
    the PWML IR, which holds exactly these rows). Raises GenerateError when the boundary refuses the whole view. ``v`` is not
    mutated."""
    from t2pw.pipeline.export_mode import DEFAULT_EXPORT_MODE, coerce_mode
    from t2pw.pipeline.strict_quarantine import quarantine_and_close
    with _env(offline):
        r = quarantine_and_close(v, strict_db=bool(opts.get("strict_db", True)), pathway_context=opts.get("pathway_context"),
                                 mode=coerce_mode(opts.get("export_mode", DEFAULT_EXPORT_MODE)))
    if not r.ok:
        raise GenerateError("quarantine boundary refused the view: " + "; ".join(r.refusal_reasons))
    _refuse_content(r.payload, pwml=True)
    return r.payload


def _sbml(v: Dict[str, Any], meta: Dict[str, Any], run_dir=None, layout: Optional[Dict[str, Any]] = None) -> str:
    from t2pw.clean_model.builder import build_from_payload
    from t2pw.clean_model.export.sbml import sbml_text
    return sbml_text(build_from_payload(v, meta, run_dir), layout=layout)


def _dm(kept_payload: Dict[str, Any], opts: Dict[str, Any]):
    """(drawing model, report) of the kept payload: the one input of the SVG, the HTML and the SBML layout."""
    from t2pw.service.final_payload import effective_pathway_name
    from t2pw.vision.drawing_model import from_payload
    return from_payload(kept_payload, effective_pathway_name(kept_payload, opts.get("pathway_name", "Generated Pathway")))


def _geometry(kept_payload: Dict[str, Any], opts: Dict[str, Any]) -> Dict[str, Any]:
    """The coordinates of the drawing the SVG shows (same model, same style choice), for the SBML Layout + Render (VIS-37 phase 2)."""
    from t2pw.vision import diagram
    return diagram.drawing_geometry(_dm(kept_payload, opts)[0])


def _drawing(kept_payload: Dict[str, Any], fmt: str, opts: Dict[str, Any]) -> str:
    """SVG or HTML drawn from the kept payload (``drawing_model``), the only drawing source. The rows folded into one node and
    the place spellings drawn as one are named in a ``<metadata>`` element of the SVG (inside the page for html), so the
    drawing says what it merged."""
    import html
    from t2pw.vision import diagram
    dm, rep = _dm(kept_payload, opts)
    text = diagram.render_svg(dm) if fmt == "svg" else diagram.render_html(dm)
    # OQ-60: every drawing is checked against the model it was drawn from, and the answer travels with it (the page's svg for html)
    svg = re.search(r"<svg .*</svg>", text, re.S)
    try:
        sc = diagram.selfcheck(dm, svg.group(0) if svg else text)
    except Exception as exc:  # a checker that cannot read the drawing must not cost the user the drawing: the metadata says so instead of "ok"
        sc = {"ok": None, "failures": ["selfcheck could not run: %s: %s" % (type(exc).__name__, exc)]}
    meta = {"selfcheck": {"ok": sc["ok"], "failures": sc["failures"]}, "drawing_source": "payload", "unresolved_names": rep["unresolved_names"], "location_merges": rep["location_merges"], "merged_by_id": rep["merged_by_id"], "merged_by_synonym": rep["merged_by_synonym"],
            "actors_not_proteins": rep["actors_not_proteins"], "modifiers_not_drawn": rep["modifiers_not_drawn"], "merged_named_rows": [{k: f[k] for k in ("name", "entity_type", "kept", "folded", "different_ids", "note")}
                                  for f in rep["merged_named_rows"]]}
    for k in ("stoichiometry_not_drawn", "enzymes_not_drawn"):  # OQ-60: what the model held and the drawing could not show, said when there is any
        if rep.get(k):
            meta[k] = rep[k]
    tag ='<metadata id="t2pw-drawing">%s</metadata>' % html.escape(json.dumps(meta, ensure_ascii=False, sort_keys=True), quote=False)
    return re.sub(r"(<svg [^>]*>)", lambda m: m.group(1) + tag, text, count=1)


def report_key(run_dir) -> str:
    """Cache-key part for the one run file the SBML reads besides the payload (removed_entity_report.json): the hash of its
    bytes. "" without a run dir or without that file, so those keys stay what they were."""
    p = Path(run_dir) / "removed_entity_report.json" if run_dir else None
    return "." + hashlib.sha256(p.read_bytes()).hexdigest()[:8] if p is not None and p.is_file() else ""


def _kgml(v: Dict[str, Any], meta: Dict[str, Any]) -> str:
    from t2pw.clean_model.builder import build_from_payload
    from t2pw.clean_model.export.kgml import kgml_text
    return kgml_text(build_from_payload(v, meta))[0]


def generate(big: Dict[str, Any], scope: ScopeSpec = DEFAULT, fmt: str = "pwml", *,
             cache_dir=None, export: Optional[Dict[str, Any]] = None, meta: Optional[Dict[str, Any]] = None,
             offline: bool = True, run_dir=None) -> bytes:
    """One format of one scoped view, as bytes.

    ``offline=True`` (default): the quarantine and the PWML export run with the PathBank DB variables blanked and the
    curator off (a process-wide env swap, for tests and replays). ``offline=False``: no swap; both steps see the
    process's real DB settings and ``os.environ`` is never written (the web server's child process).

    ``export``: PWML export controls (pathway_name, strict_db, export_mode, pathway_context); the default is the
    exporter's own. ``meta``: paper metadata for SBML/KGML (clean model ``read_run_meta``). Both, plus the two
    environment switches the PWML bytes depend on (T2PW_FINAL_PAYLOAD, T2PW_PWML_LAYOUT), are part of the
    cache key next to the view hash, so a different control never returns another control's bytes.
    The drawing (svg, html) and the SBML are built from ONE payload under the output rules (``_kept``, OQ-20: no database id
    needed, regulation kept, a single enzyme is a protein, ``mentioned_not_placed``). SBGN and KGML are built from the graph the
    PWML export keeps (``_kept_pwml``: the strict quarantine decision under the same controls). The PWML export never sees the
    output-only keys, so its bytes do not depend on them; "json" is the view itself, before any decision.
    ``run_dir``: the run folder; SBML reads its ``removed_entity_report.json`` for the omission notes. The report's hash is
    part of the SBML cache key only; with ``run_dir=None`` every key and every output is what it was.
    Raises GenerateError, with the PWML export's own message, when "pwml" is asked and that export refuses the view. When the
    PWML exporter ALONE refused (``refusal.pwml_only_refusal``: PWML_IR_ codes, "PWML IR validation failed") the other formats
    are still built (VIS-37): SBML and KGML from the kept payload, SBGN uses the PWML IR only when PWML exported, and SVG/HTML
    are always drawn from the kept payload (``drawing_model``), never from the PWML IR. Any other PWML-step
    refusal (quarantine, Stage-3 revalidation, controls changed, required-field gate, pre-freeze ...) raises for every
    format but json.
    """
    if fmt not in FORMATS:
        raise ValueError("fmt must be one of %s, got %r" % (", ".join(FORMATS), fmt))
    v = view(big, scope)
    if scope.paper_only:
        v = _paper_recovered(v)
    opts, meta = dict(export or {}), dict(meta or {})
    from t2pw.pwml.layout import layout_version
    from t2pw.service.final_payload import final_payload_enabled
    env = {"final_payload": final_payload_enabled(), "layout": layout_version()}  # both change the PWML bytes
    if not offline:
        env["offline"] = False  # a DB-backed export is not the offline one; the default key is unchanged
    vh, oh = _sha(_canon(v)), _sha(_canon([opts, meta, env]))[:8]
    cache = Path(cache_dir) if cache_dir else None
    hit = cache / ("%s.%s%s.%s" % (vh, oh, report_key(run_dir) if fmt == "sbml" else "", fmt)) if cache else None
    if hit is not None and hit.exists():
        return hit.read_bytes()

    def pwml() -> Tuple[Optional[bytes], dict, Optional[str]]:
        k = vh + oh
        if k not in _MEMO:
            if len(_MEMO) >= 4:
                _MEMO.pop(next(iter(_MEMO)))
            pv = _pwml_view(v)  # the PWML export never sees the output-only keys
            _MEMO[k] = _export_pwml(pv, opts) if offline else _export_pwml(pv, opts, offline=False)  # default call shape unchanged
        return _MEMO[k]

    def kept(fn=_kept, tag="") -> Dict[str, Any]:  # the output payload (drawing, SBML); fn=_kept_pwml: what PWML keeps (SBGN, KGML)
        k = tag + vh + oh
        if k not in _KEPT:
            if len(_KEPT) >= 8:
                _KEPT.pop(next(iter(_KEPT)))
            _KEPT[k] = fn(v, opts) if offline else fn(v, opts, offline=False)
        return _KEPT[k]

    if fmt == "json":
        out = json.dumps(v, ensure_ascii=False, indent=1).encode("utf-8")  # the view itself, before any quarantine
    elif fmt == "pwml":
        xml, _ir, err = pwml()
        if xml is None:
            raise GenerateError(err)
        out = xml
    else:
        xml, ir, err = pwml()
        if xml is None and not pwml_only_refusal(err):
            raise GenerateError(err)  # the payload itself is refused (quarantine, Stage 3, required fields ...): no format
        if fmt == "sbml":
            kp = kept()  # from the kept payload alone (a PWML-only refusal does not block it); the layout is the drawing the svg shows
            out = _sbml(kp, meta, run_dir, _geometry(kp, opts)).encode("utf-8")
        elif fmt == "kgml":
            out = _kgml(kept(_kept_pwml, "pwml:"), meta).encode("utf-8")
        elif fmt == "sbgn":
            from t2pw.vision.export_sbgn import sbgn_text
            out = sbgn_text(kept(_kept_pwml, "pwml:"), ir=ir if xml is not None else None).encode("utf-8")  # the IR's coordinates only when PWML exported
        else:  # the drawing is ours: always from the kept payload, never from the PWML IR
            out = _drawing(kept(), fmt, opts).encode("utf-8")
    if hit is not None:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = hit.with_name("%s.%d.tmp" % (hit.name, os.getpid()))
        tmp.write_bytes(out)
        os.replace(tmp, hit)  # atomic: a concurrent reader never sees half a file
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m t2pw.vision.generate", description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="a run directory (final_mapped.json) or a big payload .json")
    ap.add_argument("--scope", default="default", help="paper | default | full | hops:N")
    ap.add_argument("--fmt", required=True, choices=FORMATS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="cache directory (optional)")
    a = ap.parse_args(argv)
    from t2pw.vision.payload import big_from_run, load_big_payload
    src, export, meta = Path(a.source), None, None
    if src.is_dir():
        from t2pw.clean_model.builder import read_run_meta
        big, export, meta = big_from_run(src), export_options_from_run(src), read_run_meta(str(src))
    else:
        big = load_big_payload(src)
    try:
        data = generate(big, parse_scope(a.scope), a.fmt, cache_dir=a.cache, export=export, meta=meta,
                        run_dir=str(src) if src.is_dir() else None)
    except GenerateError as e:
        print("generate: %s" % e, file=sys.stderr)
        return 2
    Path(a.out).write_bytes(data)
    print("%s: %d bytes" % (a.out, len(data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
