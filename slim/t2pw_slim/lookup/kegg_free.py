"""KEGG reactions with nothing to check a gene against (job 36, ERRORS.md A20 part 1, ruling 1 of the product owner).

A KEGG reaction with no KO and no complete EC number (heme R03195, carotenoid R06958) cannot pass the gene test, so it stayed `possible`.
It may now be solid when
1. it is on the organism's own KEGG map: the step came from map NNNNN and KEGG lists ``<code>NNNNN`` for the organism (hsa00860, ath00906).
   KEGG lists no reactions under an organism's map (link/rn/hsa00860 is empty; its KGML holds only the reactions that have a gene), so
   "on the organism's map" is read as "the map the step came from exists for the organism", or
2. KEGG calls it spontaneous (NAME or COMMENT says spontaneous or non-enzymatic) and its substrate and product sit on confirmed steps.
This file holds the tests; ``kegg_promote.promote`` applies them (and the direction and copy checks it already makes).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .kegg_parse import BATCH, _get

MAP = re.compile(r"KEGG map (map\d{5})")
SPONT = re.compile(r"spontaneous|non-?enzymatic", re.I)


def organism_maps(f: Any, code: str) -> set[str]:
    """The pathway ids KEGG has for the organism (hsa00860)."""
    return {ln.split("\t")[0].removeprefix("path:") for ln in _get(f, "list/pathway/" + code).splitlines() if "\t" in ln}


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
    """No KO and no complete EC number (none at all, or only 2.1.1.-): no gene can be looked for."""
    return bool(entry) and not ko and all("-" in x for ln in entry.get("ENZYME", []) for x in ln.split())


def spontaneous(entry: dict) -> Optional[str]:
    """The KEGG words that call the reaction spontaneous, or None."""
    m = SPONT.search(" ".join(entry.get("NAME", []) + entry.get("COMMENT", [])))
    return m[0] if m else None


def own_map(evidence: Any, code: str, maps: set[str]) -> Optional[str]:
    """The organism's map (hsa00860) for a step whose KEGG evidence says it came from map00860, when KEGG has that map for the organism."""
    for e in evidence:
        if (m := MAP.search(e.note or "")) and code + m[1][3:] in maps:
            return code + m[1][3:]
    return None


def lift(f: Any, code: str, mid: str, rn: dict, rids: list[str]) -> set[str]:
    """Of the map reactions ``rids`` (not taken as gene-backed), those that are unchecked, when the organism has the map: the frame keeps
    them all (no MAP_CAP), because promote can make them solid (heme R04971, carotenoid R07576 were cut by the cap)."""
    if not code or code + mid[3:] not in organism_maps(f, code):
        return set()
    ko = kos(f, [x for x in rids if x in rn])
    return {x for x in rids if unchecked(rn.get(x, {}), ko.get(x))}
