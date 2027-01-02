"""Where each molecule of a step is written: the one decision the SBML, the drawing and the page's "all joined" share (job 433).

A step keeps its place, and so does its enzyme. ``Where.cell(r, eid)`` is the place the rule gives a molecule of step r (today: the
step's own place); ``home`` then folds a part of an organelle into the organelle (job 209); ``of`` is both. ``pieces`` counts the
graph the SBML has: one node per molecule and place, a step joins its molecules, a solid transport joins its two ends.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from ..build.places import KNOWN
from ..build.rejoin import INSIDE
from ..lookup.db_place import _key
from ..model import Compound, Pathway, Reaction

NOWHERE = "not_stated"
# job 209: the parts that share their molecules with the organelle around them (not an outer membrane or an intermembrane space)
PART_OF = {k: INSIDE[k] for k in ("chloroplast_stroma", "mitochondrial_inner_membrane", "er_membrane", "golgi_membrane", "lysosomal_lumen")}


def shown(r: Reaction) -> bool:
    """A step of the SBML and the drawing: not a summary of other steps, and it changes something (no empty side, not the same
    compounds on both sides; pwml's reaction_sides leaves that out too)."""
    return bool(not r.summary_of and r.inputs and r.outputs and {p.ref for p in r.inputs} != {p.ref for p in r.outputs})


class Where:
    def __init__(self, pw: Pathway):
        self.els = pw.by_id()
        self.rx = [r for r in pw.reactions if r.status != "possible" and shown(r)]
        self.tx = [t for t in pw.transports if t.status != "possible"]
        self.ends = {(c, e) for t in self.tx for c in t.cargo for e in (t.from_place, t.to_place)}
        self.moved = {c for t in self.tx for c in t.cargo if PART_OF.get(t.from_place) == t.to_place or PART_OF.get(t.to_place) == t.from_place}
        self.pointed: dict[str, list[str]] = {}  # step id -> molecules written in a place the step itself does not state
        own = {(r.id, p.ref): r.place for r in self.rx for p in r.inputs + r.outputs}
        self._at(own)
        self.cells = self.rule(own)
        self._at(self.cells)

    def _at(self, cells: dict) -> None:
        self.at = {(e, p) for (_, e), p in cells.items()} | self.ends

    def rule(self, own: dict[tuple[str, str], Optional[str]]) -> dict[tuple[str, str], Optional[str]]:
        """The one rule: {(step id, molecule): place} from the step's own place. B: a molecule of a step with no place is written where
        the placed steps and transport ends have it when that is exactly one place (after ``home``) and the step's
        recorded places, if any, name it, a part of it or the organelle around it; else it stays "not stated"."""
        seen: dict[str, set] = {}
        for e, p in [(e, p) for (_, e), p in own.items()] + list(self.ends):
            if p:
                seen.setdefault(e, set()).add(self.home(e, p))
        rec = {r.id: {k for x in r.recorded_places for v in x["places"] if (k := _key(v)) in KNOWN} for r in self.rx}
        out = {}
        for (rid, e), p in own.items():
            one = seen.get(e, ())
            to = next(iter(one)) if len(one) == 1 else None
            if to and rec[rid] and not any(k == to or INSIDE.get(k) == to or INSIDE.get(to) == k for k in rec[rid]):
                to = None  # the step's own enzyme record names places and not this one: not stated
            out[rid, e] = p or to
            if out[rid, e] and not p and e not in self.pointed.setdefault(rid, []):
                self.pointed[rid].append(e)
        self.pointed = {k: v for k, v in self.pointed.items() if v}
        return out

    def home(self, eid: str, place: Optional[str]) -> Optional[str]:
        whole = PART_OF.get(place)
        return whole if whole and isinstance(self.els[eid], Compound) and eid not in self.moved and (eid, whole) in self.at else place

    def cell(self, r: Reaction, eid: str) -> Optional[str]:
        return self.cells.get((r.id, eid), r.place)

    def of(self, r: Reaction, eid: str) -> Optional[str]:
        return self.home(eid, self.cell(r, eid))

    def pieces(self, steps: list[Any], ins: dict[str, set], outs: dict[str, set], cut: bool = True) -> int:
        """Pieces of the written graph over the link molecules ``ins``/``outs`` of ``steps``. With ``cut`` a step with no place of its
        own that reaches molecules in two real places joins only the larger group (the other links are unresolved crossings)."""
        up: dict = {}

        def find(x):
            while up.setdefault(x, x) != x:
                up[x] = up[up[x]]
                x = up[x]
            return x

        nodes, mols = set(), set()
        for r in steps:
            ms = ins[r.id] | outs[r.id]
            mols |= ms
            ns = [(m, self.of(r, m) or NOWHERE) for m in sorted(ms)]
            nodes |= set(ns)
            if cut and not r.place and len(real := Counter(p for _, p in ns if p != NOWHERE)) > 1:
                keep = max(sorted(real), key=real.get)
                ns = [n for n in ns if n[1] in (NOWHERE, keep)]
            for n in ns[1:]:
                up[find(n)] = find(ns[0])
        for t in self.tx:
            if t.scope != "neighbour":
                for c in t.cargo:
                    if c in mols:
                        up[find((c, self.home(c, t.from_place) or NOWHERE))] = find((c, self.home(c, t.to_place) or NOWHERE))
        return max(len({find(n) for n in nodes}), 1)
