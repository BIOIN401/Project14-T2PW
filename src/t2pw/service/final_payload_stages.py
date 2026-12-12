"""OQ-02: the one seam for the payload stages that run after identifier mapping.

A stage is ``fn(payload, ctx) -> report dict``; it changes ``payload`` in place and the LIST must be idempotent (applying
``STAGES`` twice gives the payload applying it once gives; ``non_idempotent_stages`` checks that). ``STAGES`` is the ordered list
``[(name, fn), ...]``. The same ``apply_output_stages`` runs in the live pipeline (the hook at the end of
``final_payload.maybe_apply_final_id_fill``) and on a saved run's ``final_mapped.json`` (replay, no LLM), so the two cannot drift.

ctx contract (a plain dict; every key is always present in the live path, any key may be missing in a replay or a test):

* ``cache``, ``today``, ``chat_fn``: **None means "use the default"**, as everywhere else in this layer: a default
  ``clean_model.fill.cache.Cache()``, ``datetime.date.today().isoformat()``, and the real LLM client
  (``final_payload_compartments._llm_gate`` / ``_ask`` treat ``chat_fn=None`` that way). The live pipeline passes None for all
  three (its only caller gives no kw); tests and the kit inject them. A stage must behave the same in all three situations, so it
  must resolve None to the default and must never read "None" as "skip". A key that is absent altogether (a bare replay) means the
  same as None.
* ``fetcher``: live, the ONE budgeted fetcher the id fill, nucleic, compartment and location steps already used
  (``T2PW_FINAL_PAYLOAD_BUDGET_S``, default 300 s, capped to the job deadline): its time may already be spent when a stage runs,
  and every request is then refused (``fetcher.refused`` grows, ``circuit_open``). A stage must treat a refusal as "no answer",
  report it, and add nothing. None in a replay without network.
* ``paper_text``: the run's paper text, or None.
* ``offline``: the layer's own LLM rule (``final_payload_compartments._llm_gate``): True when ``T2PW_FINAL_PAYLOAD_BUDGET_S`` is 0
  (the offline switch: no LLM call at all), or when no ``chat_fn`` was injected and ``T2PW_OFFLINE_CURATOR`` is truthy (the real
  client is off). So an injected ``chat_fn`` is usable under ``T2PW_OFFLINE_CURATOR`` (kit and tests inject a deterministic one),
  and a stage must make no LLM call when ``offline`` is True. For the deadline and network-down gates call ``_llm_gate`` itself.
* ``state``: the run's state mapping (or None); an LLM-choosing stage applies the ``_llm_gate`` job-deadline gate from
  ``state.get(final_payload.DEADLINE_STATE_KEY)``.
* ``organism``: the organism name from the Stage-0 context ("" when unknown).

A stage that needs a missing/empty input does nothing and says so in its report.

In the live pipeline the stages run only when ``T2PW_FINAL_PAYLOAD`` is on (the default): ``maybe_apply_final_id_fill`` returns ``{}``
before the hook when it is off. ``apply_output_stages`` itself (replay, kit) checks only ``T2PW_OUTPUT_STAGES``. The stage reports
are the report's ``output_stages`` section; a live run writes it to ``final_payload_fill_report.json`` when it is non-empty.

LLM choice, in one rule: ``chat_fn`` None means the real client; a stage may ask a model only when ``ctx["offline"]`` is False AND
``final_payload_compartments._llm_gate(ctx["state"], ctx["chat_fn"], ctx["fetcher"])`` returns None. Network availability is the
fetcher's business (a refusal or None = cache only), not ``offline``'s.

What a stage author must know that the ctx does not say:

* The pre-freeze resolver runs AFTER the stages (``final_payload.prefreeze_with_final_fill``) and renames compound rows. If it
  refuses (``PrefreezeResolutionError``), ALL stages' changes for the pathway are rolled back together (the fill, merge, compartments
  and locations are kept), the resolver is retried once, and the only trace is ``output_stages_rolled_back_after_resolver_error`` in the
  report. A stage's own offline tests that call ``apply_output_stages`` directly never see this: also test the stage through
  ``prefreeze_with_final_fill`` with a resolver that refuses your rows.
* Live, a stage sees the payload BEFORE the resolver. A replay of a saved ``final_mapped.json`` sees it AFTER the resolver (canonical
  names, ``raw_name``, ``synonyms``) and, for any run made after the stage existed, after an earlier run of the stage itself. So match
  on identifiers and synonyms, never on the raw name alone, and be idempotent on your own output.
* Tests register a stage with ``monkeypatch.setattr(final_payload_stages, "STAGES", [...])`` (``_run`` reads the module global at call
  time), never with ``STAGES.append`` or ``STAGES[:] = ...``, which leak into every later test in the process. Once a stage is
  registered at import, every existing test that reaches ``maybe_apply_final_id_fill`` runs it with ``cache=None``, i.e. the on-disk
  ``<tree>/clean_model_cache``.

Registered stages, in order: ``resolve_states`` (OQ-50: one state per place, ``final_payload_merge``), ``chebi_crosscheck`` (OQ-18: removes a ChEBI id that ChEBI contradicts or does not know; ``final_payload_chebi_check``),
``reaction_anchoring`` (OQ-40). ``chebi_crosscheck`` also runs a SECOND time after the pre-freeze resolver (``prefreeze_with_final_fill`` ->
``run_stage_again``; report ``output_stages["chebi_crosscheck_after_resolver"]``), because the resolver can still stamp a PathBank ChEBI id:
every shipped id is checked, and a live run sees what a replay of ``final_mapped.json`` sees.

Fail open per stage: the payload is copied before each stage; a raising stage is rolled back, reported as
``{"error": "<type>: <message>"}``, and the next stage still runs. ``T2PW_OUTPUT_STAGES`` unset or empty is on; ``0``,
``false``, ``no``, ``off`` turns it off (returns ``{}``, payload untouched).
"""
from __future__ import annotations

import copy
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

STAGES: List[Tuple[str, Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]]] = []


def output_stages_enabled() -> bool:
    return os.environ.get("T2PW_OUTPUT_STAGES", "").strip().casefold() not in ("0", "false", "no", "off")


def _run(payload: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    """One pass over ``STAGES`` with the per-stage rollback; no flag check."""
    return {name: _run_one(fn, payload, ctx) for name, fn in list(STAGES)}


def _run_one(fn: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]], payload: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    snapshot = copy.deepcopy(payload)
    try:
        return fn(payload, ctx)
    except Exception as exc:  # fail open: the payload is exactly what it was before this stage
        payload.clear()
        payload.update(snapshot)
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_stage_again(name: str, payload: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Run ONE registered stage again (same per-stage rollback); None when the flag is off or no such stage is registered.
    ``final_payload.prefreeze_with_final_fill`` uses it to run ``chebi_crosscheck`` a second time AFTER the pre-freeze resolver."""
    fn = dict(STAGES).get(name)
    return _run_one(fn, payload, ctx) if fn is not None and output_stages_enabled() else None


def apply_output_stages(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run ``STAGES`` in order on ``payload`` (in place); return ``{name: report}``. Never raises for a stage error."""
    if not output_stages_enabled():
        return {}
    return _run(payload, ctx if ctx is not None else {})


def non_idempotent_stages(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> List[str]:
    """Empty when applying the list twice gives the payload applying it once gives (the brief's definition). Otherwise the names
    that break it: ``"<list>"`` when the whole list differs on the second pass, plus each stage that is not idempotent on its own
    (run twice in a row on the payload as the list hands it over). Works on copies; ``payload`` is not touched. Same per-stage
    rollback as ``apply_output_stages``; the flag is ignored (this is a check, not a run)."""
    ctx = ctx if ctx is not None else {}
    bad: List[str] = []
    once = copy.deepcopy(payload)
    _run(once, ctx)
    twice = copy.deepcopy(once)
    _run(twice, ctx)
    if twice != once:
        bad.append("<list>")
    work = copy.deepcopy(payload)
    for name, fn in list(STAGES):
        before = copy.deepcopy(work)
        try:
            fn(work, ctx)
        except Exception:
            work.clear()
            work.update(before)
            continue
        first = copy.deepcopy(work)
        try:
            fn(work, ctx)
        except Exception:  # the second application raised: keep the first-pass result, as apply_output_stages would
            work.clear()
            work.update(first)
            continue
        if work != first:
            bad.append(name)
    return bad


from t2pw.service.final_payload_chebi_check import crosscheck_chebi  # noqa: E402
from t2pw.service.final_payload_merge import resolve_states  # noqa: E402
from t2pw.service.final_payload_reactions import anchor_reactions, consolidate_reactions  # noqa: E402

STAGES.append(("resolve_states", resolve_states))  # OQ-50: first, so the later stages read the merged states
STAGES.append(("chebi_crosscheck", crosscheck_chebi))  # OQ-18: before anchoring, so a reaction never matches a participant on a wrong id
STAGES.append(("reaction_anchoring", anchor_reactions))
STAGES.append(("reaction_consolidation", consolidate_reactions))

# F3 core-A: the source router's three stages (T2PW_SOURCE_ROUTER, default OFF), placed by the names of the stages present.
# This call stays the LAST statement of the module: a stage appended after it would run after the router's report.
from t2pw.service.final_payload_router import install_stages  # noqa: E402

install_stages(STAGES)
