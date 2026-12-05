"""One location model for the drawing and the SBML compartments (VIS-37 phase 1b). Display only: the payload is never changed.

A state's place is a path tissue > cell type > subcellular location, read from the state's own fields. Three rules:

* A generic subcellular location ("cell", "whole cell", nothing) does not hide the tissue or the cell type above it: a state
  of tissue "bile" in "cell" is the place "bile", not a place called "cell" shared with every other tissue.
* A cell type's organelle is that cell type's: "cytosol" of hepatocyte and "cytosol" of macrophage are two places.
* Trivial spelling variants are one term: equal after case-folding, whitespace trim and singular / plural of the last word
  (hepatocyte / hepatocytes, taste bud / taste buds). Different terms never merge (Kupffer cell and macrophage stay apart);
  there is no synonym table and no ontology. Each merge is recorded (``Registry.merges``) so the drawing and the SBML can say so.

The tissue enters a place's identity only when it is the deepest thing known (a generic subcellular location and no cell
type). Under a cell type or a named organelle it is context: the same cell type stated with and without a tissue is one place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

GENERIC = frozenset({"", "cell", "whole cell"})  # a subcellular location that names no place of its own
_SUB_KEYS = ("subcellular_location", "subcellular-location", "compartment", "compartment_canonical")
KINDS = ("tissue", "cell type", "location")


def clean(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v or "").strip())


def fold(v: Any) -> str:
    """The spelling key of a place term: case-folded, whitespace collapsed, the last word singular."""
    words = clean(v).casefold().split(" ")
    w = words[-1]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        words[-1] = w[:-1]
    return " ".join(words)


def sub_text(state: dict) -> str:
    return next((clean(state.get(k)) for k in _SUB_KEYS if clean(state.get(k))), "")


@dataclass(frozen=True)
class Place:
    key: tuple          # identity of the place
    name: str           # a unique display name (the SBML compartment name)
    level: str          # "tissue" | "sub" | "cell_type" | "cell"
    tissue: str         # display spellings; "" when not stated
    cell_type: str
    sub: str            # the named subcellular location; "" when generic or absent
    draw_loc: str       # the location the drawing names this place by
    group: str          # the cell type the drawing groups it under


class Registry:
    """Spellings seen per kind, and the place of each state. ``scan`` first, then ``place``: the display spelling of a term
    is the first singular spelling seen (the first spelling if none is singular), so it does not depend on the state order."""

    def __init__(self) -> None:
        self._seen: Dict[str, Dict[str, List[str]]] = {k: {} for k in KINDS}
        self._ct_tissue: Dict[str, Set[str]] = {}

    def see(self, kind: str, text: Any) -> None:
        t = clean(text)
        if t:
            sp = self._seen[kind].setdefault(fold(t), [])
            if t not in sp:
                sp.append(t)

    def scan(self, kept: Dict[str, Any]) -> "Registry":
        ents = kept.get("entities") if isinstance(kept.get("entities"), dict) else {}
        for bucket, kind in (("tissues", "tissue"), ("cell_types", "cell type"), ("subcellular_locations", "location")):
            for row in ents.get(bucket) or []:
                if isinstance(row, dict):
                    self.see(kind, row.get("name"))
        for s in kept.get("biological_states") or []:
            if isinstance(s, dict):
                self.see("tissue", s.get("tissue"))
                self.see("cell type", s.get("cell_type"))
                self.see("location", sub_text(s))
                if clean(s.get("tissue")) and clean(s.get("cell_type")):
                    self._ct_tissue.setdefault(fold(s["cell_type"]), set()).add(fold(s["tissue"]))
        return self

    def name(self, kind: str, text: Any) -> str:
        t = clean(text)
        if not t:
            return ""
        f = fold(t)
        sp = self._seen[kind].get(f) or [t]
        return next((x for x in sp if clean(x).casefold() == f), sp[0])

    def place(self, state: dict) -> Optional[Place]:
        """The place of one biological state (a dict as the payload has it); None when it states nothing."""
        t, ct = self.name("tissue", state.get("tissue")), self.name("cell type", state.get("cell_type"))
        raw = sub_text(state)
        sub = "" if fold(raw) in GENERIC else self.name("location", raw)
        if sub:
            return Place(("c", fold(ct), fold(sub)), "%s (%s)" % (sub, ct) if ct else sub, "sub", t, ct, sub, sub, ct)
        generic = self.name("location", raw) or "cell"
        if ct:
            return Place(("c", fold(ct), ""), ct, "cell_type", t, ct, "", generic, ct)
        if t:
            return Place(("t", fold(t)), t, "tissue", t, "", "", t, "")
        if raw:
            return Place(("c", "", ""), generic, "cell", "", "", "", generic, "")
        return None

    def parent(self, place: Place) -> Optional[Place]:
        """The place this one lies in, where the data gives the hierarchy: an organelle of a cell type lies in that cell type,
        a cell type lies in its tissue when every state naming both names the same one. Nothing else is inferred."""
        if place.level == "sub" and place.cell_type:
            return self.place({"cell_type": place.cell_type})
        if place.level == "cell_type":
            ts = self._ct_tissue.get(fold(place.cell_type)) or set()
            return self.place({"tissue": next(iter(ts))}) if len(ts) == 1 else None
        return None

    def merges(self) -> List[Dict[str, Any]]:
        """Every term that was written more than one way and is drawn as one: ``{kind, kept, merged}``."""
        out = []
        for kind in KINDS:
            for f, sp in self._seen[kind].items():
                if len(sp) > 1:
                    kept = self.name(kind, sp[0])
                    out.append({"kind": kind, "kept": kept, "merged": [x for x in sp if x != kept],
                                "note": "%s spellings drawn as one: %s" % (kind, "; ".join(sp))})
        return out
