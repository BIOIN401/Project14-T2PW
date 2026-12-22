"""The one place a KEGG database step goes solid (job 55, ERRORS.md A38; one rule since job 58, A41).

The rule: a map step is solid when the map is the pathway's own (its title is the pathway name: ``own_map``) and the organism has a gene for
the reaction; it is written in KEGG's direction and a step of ours never decides it. Any other database step stays `possible`: the table of
saved runs (job 58) shows chains, routes and joins to solid steps are right about half the time or less, an own map's gene-backed steps a little over half (214 right, 176 wrong), a bigger map's about one in six.
The frame (kegg.py) applies it to the steps it adds; ``make_solid``, which the later rules (bridge, spontaneous, one-sided in kegg_promote.py and
kegg_onesided.py) call, applies it to the `possible` steps they find. The copy test and the hubs they all use live here too.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

from ..checks.shape import HUB
from ..model import Pathway
from ..vendor.currency import is_currency


DEPTH = 2  # hops from the solid steps that the bridge and spontaneous rules may chain (kegg_promote.py)
MAP = re.compile(r"KEGG map map\d+ \((.*?)\), reaction")


def _same(a: str, b: str) -> bool:
    return re.sub(r"[^a-z0-9]+", " ", a.casefold()).strip() == re.sub(r"[^a-z0-9]+", " ", b.casefold()).strip()


def own_map(pw: Pathway, title: str) -> bool:
    """The KEGG map ``title`` is the pathway itself: its name is the pathway's name (Purine metabolism), not a bigger map that holds it."""
    return _same(title, pw.name)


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


def make_solid(pw: Pathway, r: Any, weak: set, note: str, acc: str = "", ev_note: str = "") -> bool:
    """Make the database step ``r`` `filled` when the rule allows it (it came from the pathway's own map), and say whether it did: it
    stays `possible` otherwise. It is made `filled` in KEGG's written direction (not reversible), and record why: ``note`` on the step, ``ev_note`` on
    its evidence for reaction ``acc``. Its id joins ``weak`` and run["weak_direction"]: no step of ours decided its direction, so it is never a source of one."""
    if not any((m := MAP.search(e.note or "")) and own_map(pw, m[1]) for e in r.evidence):
        return False
    r.status, r.reversible = "filled", None
    weak.add(r.id)
    pw.run.setdefault("weak_direction", []).append(r.id)
    if ev_note:  # new objects: the evidence is shared with the step's compounds and protein
        r.evidence = [dataclasses.replace(e, note=(e.note or "") + ev_note) if e.accession == acc else e for e in r.evidence]
    pw.note(r.id, "info", note)
    return True
