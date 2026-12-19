"""KEGG modules found from the pathway's own compounds (job 23), for the skipped-step check when the name finds none.

A coarse paper step ("GGPP -> phytoene -> lycopene") has no module named after the pathway ("Carotenoid biosynthesis"),
but KEGG module M00097 lists both GGPP and lycopene. A module that holds at least two of our main compounds can say
what lies between them; the caller applies the same organism-gene filter and the same anchor rule as for a name-found one.
"""
from __future__ import annotations

from typing import Any, Iterator

from ..model import Pathway
from ..vendor.currency import is_currency
from .http import FetchError


def from_compounds(pw: Pathway, f: Any) -> Iterator[tuple[str, str, list[str]]]:
    """(module id, module name, names of our shared compounds), the module with most shared compounds first, ties in KEGG's
    (id) order. Our main compounds: a KEGG C id, in a reaction, not a side compound, not currency. One link call each."""
    from .kegg import _get, entries
    used = {p.ref for r in pw.reactions for p in r.inputs + r.outputs}
    mods: dict[str, list[str]] = {}
    try:
        for c in pw.compounds:
            if c.id in used and c.kegg and c.kegg[0] == "C" and not c.side and not is_currency(c.name):
                for line in _get(f, f"link/module/cpd:{c.kegg}").splitlines():
                    mid = line.partition("\t")[2].split(":")[-1].strip()
                    if mid.startswith("M") and c.name not in mods.setdefault(mid, []):
                        mods[mid].append(c.name)
        ranked = sorted((m for m in mods if len(mods[m]) >= 2), key=lambda m: (-len(mods[m]), m))
        names = entries(f, "md", ranked)
    except FetchError as e:
        pw.note("pathway", "warn", f"KEGG check: KEGG modules could not be searched from the pathway's compounds ({e}).")
        return
    for mid in ranked:
        yield mid, " ".join(names.get(mid, {}).get("NAME", [mid])), mods[mid]
