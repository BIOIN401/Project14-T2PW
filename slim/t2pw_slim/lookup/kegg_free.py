"""KEGG reactions with nothing to check a gene against (job 36, ERRORS.md A20 part 1 and A22, ruling 1 of the product owner).

A KEGG reaction with no KO and no EC number at all (a partial one such as 2.1.1.- is an EC, so it is outside this rule) cannot pass the
gene test, so it stayed `possible`. It may now be solid only if
1. it is listed in the KGML of the organism's own map (hsa00860, ath00906). KEGG lists only the reactions an organism has a gene for there
   (hsa00860: 25 of 175), so a reaction with no EC and no KO is never listed and this branch admits nothing today, or
2. KEGG calls it spontaneous or non-enzymatic (COMMENT or NAME: R03166 "spontaneous", R03195 "non-enzymatic") and its substrate and its
   product sit on steps already confirmed in the organism (stated steps, and filled steps whose evidence names an organism gene). A step
   this rule promotes never counts as confirmed, so such steps cannot vouch for each other.
This file holds the tests; ``kegg_promote.free_steps`` applies them with the direction and copy checks of the bridge rule.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .kegg_parse import BATCH, _get

MAP = re.compile(r"KEGG map map(\d{5})")
SPONT = re.compile(r"spontaneous|non-?enzymatic", re.I)


def kgml_reactions(f: Any, map_id: str) -> set[str]:
    """The reaction ids the KGML of an organism map lists (``hsa00860``); empty when the organism has no such map."""
    text = _get(f, f"get/{map_id}/kgml")
    return {x for n in re.findall(r'<reaction [^>]*name="([^"]*)"', text) for x in n.replace("rn:", "").split()}


def kos(f: Any, rids: list[str]) -> dict[str, list[str]]:
    """{reaction: its KOs} (link/ko in batches)."""
    out: dict[str, list[str]] = {}
    for i in range(0, len(rids), BATCH):
        for ln in _get(f, "link/ko/" + "+".join("rn:" + x for x in rids[i:i + BATCH])).splitlines():
            a, _, b = ln.partition("\t")
            if b:
                out.setdefault(a.removeprefix("rn:"), []).append(b.removeprefix("ko:"))
    return out


def unchecked(entry: dict, ko: Any) -> bool:
    """No KO and no EC number at all: no gene can be looked for."""
    return bool(entry) and not ko and not any(x for ln in entry.get("ENZYME", []) for x in ln.split())


def spontaneous(entry: dict) -> Optional[str]:
    """The KEGG words that call the reaction spontaneous, or None."""
    m = SPONT.search(" ".join(entry.get("NAME", []) + entry.get("COMMENT", [])))
    return m[0] if m else None


def own_map(evidence: Any, code: str) -> Optional[str]:
    """The organism's map id (hsa00860) for a step whose KEGG evidence says it came from map00860."""
    for e in evidence:
        if m := MAP.search(e.note or ""):
            return code + m[1]
    return None
