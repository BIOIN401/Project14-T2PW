"""The one place a KEGG database step goes solid (job 55, ERRORS.md A38).

The rules still decide which `possible` steps qualify (the frame's route and chain rules in kegg.py, then here: bridge, spontaneous and one-sided in
kegg_promote.py and kegg_onesided.py, and the turned step of build/orient.py). What they share lives here: the copy test and the hubs they all
use, and ``make_solid``, which writes the status and the reason (KEGG's written direction kept, the step never a direction source, the note).
"""
from __future__ import annotations

import dataclasses
from typing import Any

from ..checks.shape import HUB
from ..model import Pathway
from ..vendor.currency import is_currency


def _kegg_ids(pw: Pathway, parts: Any) -> tuple[set[str], set[str]]:
    """(our compound ids, their KEGG ids) of the main (not side, not currency) compounds of one side of a step."""
    cs = [c for p in parts if (c := pw.compound(p.ref)) is not None and not c.side and not is_currency(c.name, kegg=c.kegg)]
    return {c.id for c in cs}, {c.kegg for c in cs if c.kegg and c.kegg[0] in "CG"}


def hub_ids(pw: Pathway) -> set[str]:
    """KEGG ids of the compounds that HUB or more solid steps use: they decide nothing (a map's possible steps do not make a hub)."""
    uses: dict[str, int] = {}
    for r in (r for r in pw.reactions if r.status != "possible"):
        for p in r.inputs + r.outputs:
            uses[p.ref] = uses.get(p.ref, 0) + 1
    return {c.kegg for c in pw.compounds if c.kegg and uses.get(c.id, 0) >= HUB}


def unresolved(pw: Pathway, parts: Any) -> bool:
    """A main compound among ``parts`` has no KEGG id, so a direction through it cannot be checked."""
    return any((c := pw.compound(x.ref)) and not c.side and not is_currency(c.name, kegg=c.kegg) and not c.kegg for x in parts)


def copy_of(pw: Pathway, li: set, ri: set, steps: list, ids: Any = _kegg_ids) -> bool:
    """A step of ``steps`` has the main compounds (li in, ri out) or runs them the other way: the database step is a copy, not a gap."""
    return any((ids(pw, x.inputs)[0], ids(pw, x.outputs)[0]) == (li, ri) or (li & ids(pw, x.outputs)[0] and ri & ids(pw, x.inputs)[0]) for x in steps)


def make_solid(pw: Pathway, r: Any, weak: set, note: str, acc: str = "", ev_note: str = "") -> None:
    """Make the database step ``r`` `filled` in KEGG's written direction (not reversible), and record why: ``note`` on the step, ``ev_note`` on
    its evidence for reaction ``acc``. Its id joins ``weak`` and run["weak_direction"]: no step of ours decided its direction, so it is never a source of one."""
    r.status, r.reversible = "filled", None
    weak.add(r.id)
    pw.run.setdefault("weak_direction", []).append(r.id)
    if ev_note:  # new objects: the evidence is shared with the step's compounds and protein
        r.evidence = [dataclasses.replace(e, note=(e.note or "") + ev_note) if e.accession == acc else e for e in r.evidence]
    pw.note(r.id, "info", note)
