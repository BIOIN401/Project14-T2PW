"""Job 165: a paper adds to the pathway, it never replaces it.

With a paper and no database step the search loop (llm/agent.py) starts from the paper's steps and never asks what it finds from
the name alone. So it runs once more on a copy with no paper and no step, and those steps join the run's pathway where every loop
step joins (agent._merge). The same checks judge them. The calls of a run with no paper, or with a database step, do not change.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from ..model import Pathway
from .agent_tools import Tools


def wanted(pw: Pathway, papers: list) -> bool:
    """A paper was read and no step comes from a database. Asked before the loop, which adds to both."""
    return bool(papers) and not any(e.kind == "db" for s in pw.reactions + pw.transports for e in s.evidence)


def blank(pw: Pathway) -> Pathway:
    """The pathway as a run with no paper would have it: the name and the organism, nothing else."""
    return Pathway(name=pw.name, organism=pw.organism, taxon=pw.taxon, lineage=pw.lineage, pathbank=pw.pathbank,
                   run=copy.deepcopy(pw.run))


def joined(items: list, more: list) -> list:
    """Both loops' (step, verdict, text), the ``possible`` ones last. A step both hold is then made by its sourced copy, and the
    other copy joins it: the Merger keeps the status of the step that is already there. No ``more``: ``items`` as it is."""
    return sorted(items + more, key=lambda x: x[1].status == "possible") if more else items


def hand_over(items: list, mine: Tools, tools: Tools, solid: bool) -> list:
    """What the run's merge needs from the second loop's tool results. ``solid``: the run already has a solid step, so no join
    of the second loop, which began with nothing, is a first one (build/scope.py passes a first step with no shared compound)."""
    tools.fetched.update(mine.fetched)
    tools.proven |= mine.proven  # a go-list step is marked as one, so the link rule covers it
    for name, cid in mine.seen.cids.items():
        if tools.seen.cids.setdefault(name, cid) != cid:
            tools.seen.cids[name] = ""  # two C numbers for one name: it sets no id (agent_ground.term_ids)
    for j in (j for s, _, _ in items for j in s.joins if solid):
        j["first"] = False
    return items


def search_alone(free: Pathway, st: dict, run_st: dict, base: Pathway, tools: Tools, f: Any, llm: Any, settings: Any,
                 run_dir: Path, fresh: bool, solid: bool = False) -> list:
    """The loop on ``free`` with its own counts ``st``, in <run>/nopaper/. Returns its (step, verdict, text) list; what the merge
    needs of its tool results goes into ``tools``, its notes into ``base`` and its cost into ``run_st``. A failure is one note and
    keeps what was proposed before it."""
    from .agent import _loop, _merge
    if getattr(llm, "refused", ""):
        return []
    d = run_dir / "nopaper"
    mine, kept, items, t0, had = Tools(free, f, settings), copy.deepcopy(free), [], time.monotonic(), len(getattr(llm, "calls", []))
    try:
        d.mkdir(exist_ok=True)
        (d / "agent.jsonl").write_text("", encoding="utf-8")
        _loop(free, kept, llm, settings, mine, d / "agent.jsonl", st, items,
              lambda: _merge(free, kept, items, mine, [], d, st, settings), fresh, t0)
    except Exception as e:  # noqa: BLE001 - this loop only adds; the run's own steps are merged whatever happens
        base.note("pathway", "warn", f"Search loop without the paper: stopped ({type(e).__name__}: {e}).")
    base.notes += [n for n in kept.notes if n not in base.notes]
    calls = getattr(llm, "calls", [])[had:]
    run_st["alone"] = {
        "calls": st["calls"], "turns": st["turns"], "steps_proposed": len(items), "llm_calls": len(calls),
        "live_llm_calls": sum(not c[1] for c in calls), "credits": round(sum((c[3] or {}).get("cost") or 0 for c in calls), 6),
        "seconds": round(time.monotonic() - t0, 1)}
    base.note("pathway", "info", f"Search loop without the paper: {len(items)} step(s) proposed, added to those of the run.")
    return hand_over(items, mine, tools, solid)
