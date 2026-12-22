"""What a KEGG database step is judged by (job 55, ERRORS.md A38; one rule since job 58, A41).

The rule: a map step is solid when the map is the pathway's own (its title is the pathway name: ``own_map``) and the organism has a gene for
the reaction; it is written in KEGG's direction and a step of ours never decides it. Any other database step stays `possible`: the table of
saved runs (job 58) shows chains, routes and joins to solid steps are right about half the time or less, an own map's gene-backed steps a little
over half (214 right, 176 wrong), a bigger map's about one in six. The frame (kegg.py) applies it to the steps it adds. No later step
promotes a `possible` step (job 62: the bridge, one-sided and spontaneous rules fired 0 times in 46 runs after job 58).
"""
from __future__ import annotations

import re
from typing import Any

from ..checks.shape import HUB
from ..model import Pathway
from ..vendor.currency import is_currency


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
