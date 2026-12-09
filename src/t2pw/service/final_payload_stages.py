"""OQ-02: the one seam for the payload stages that run after identifier mapping.

A stage is ``fn(payload, ctx) -> report dict``; it changes ``payload`` in place and must be idempotent. ``STAGES`` is the
ordered list ``[(name, fn), ...]``. The same ``apply_output_stages`` runs in the live pipeline (the hook at the end of
``final_payload.maybe_apply_final_id_fill``) and on a saved run's ``final_mapped.json`` (replay, no LLM), so the two
cannot drift.

``ctx`` is a plain dict a stage may read; every key may be missing, and a stage that needs a missing one does nothing and
says so in its report: ``fetcher``, ``cache``, ``today``, ``paper_text``, ``chat_fn``, ``offline``.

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


def apply_output_stages(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run ``STAGES`` in order on ``payload`` (in place); return ``{name: report}``. Never raises for a stage error."""
    if not output_stages_enabled():
        return {}
    ctx = ctx if ctx is not None else {}
    reports: Dict[str, Any] = {}
    for name, fn in list(STAGES):
        snapshot = copy.deepcopy(payload)
        try:
            reports[name] = fn(payload, ctx)
        except Exception as exc:  # fail open: the payload is exactly what it was before this stage
            payload.clear()
            payload.update(snapshot)
            reports[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return reports


def non_idempotent_stages(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> List[str]:
    """Names of the stages whose second application changes the payload. Works on a copy; ``payload`` is not touched.
    Stages run in order, each one twice (a stage error is ignored here, as in ``apply_output_stages``)."""
    ctx = ctx if ctx is not None else {}
    work = copy.deepcopy(payload)
    bad: List[str] = []
    for name, fn in list(STAGES):
        before = copy.deepcopy(work)
        try:
            fn(work, ctx)
            once = copy.deepcopy(work)
            fn(work, ctx)
        except Exception:
            work = before
            continue
        if work != once:
            bad.append(name)
    return bad
