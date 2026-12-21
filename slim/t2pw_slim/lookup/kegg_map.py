"""Which reactions of a KEGG map lie on a route to the target (job 18).

A map is undirected, so its reactions are only `possible`. The ones that lead to the target can be promoted:
start from reactions with the target among their products, then take reactions that make a substrate of a taken one.
KEGG's own direction of each equation is kept; a reaction that only makes the target when read backwards is not taken.
A reaction whose consumed side is all currency after the skip (MAT, R00177: Pi + PPi + SAM) is not taken either.
"""
from __future__ import annotations

BACK = 4  # steps back from the target
DEPTH = 2  # job 29: hops from the solid steps that a map reaction may be chained


def on_route(eqs: dict, targets: set[str], skip: set[str], allowed: set[str], back: int = BACK) -> set[str]:
    """The reaction ids on a route to the targets.
    eqs: {id: (left, right)} as ``kegg.equation`` gives them; targets and skip are compound ids (skip: cofactors and
    other currency, which would pull in every reaction); allowed: the reactions the organism has a gene for."""
    need, got = set(targets), set()
    for _ in range(back):
        step = {}
        for rid in sorted(allowed - got):
            left, right = ({c for c, _ in side} - skip for side in eqs[rid])
            if left and right & need and not left & need:  # left empty after the skip (R00177: Pi + PPi + SAM): no real substrate
                step[rid] = left
        got |= step.keys()
        need |= {c for subs in step.values() for c in subs}
    return got


def grow(eqs: dict, made: set[str], eaten: set[str], skip: set[str], allowed: set[str]) -> set[str]:
    """Job 29: the rest of a map, chained to solid steps. ``made`` and ``eaten`` are the compound ids (KEGG) that stated or
    filled steps make and use. A reaction of ``allowed`` is taken, in KEGG's written direction and never turned, when exactly
    one side shares a compound outside ``skip`` with the chain and that fits the direction: its substrate is a compound a solid
    step makes or uses, or its product is one a solid step uses. A reaction that would have to be turned (its product is only
    made by solid steps), or that touches the chain on both sides, is left out and stays `possible`. A taken reaction's
    compounds join the chain for the next hop (DEPTH hops, each judged against the chain as the hop began)."""
    made, eaten, out = set(made), set(eaten), set()
    for _ in range(DEPTH):
        got = []
        for rid in sorted(allowed - out):
            left, right = ({c for c, _ in side} - skip for side in eqs[rid])
            tl, tr = left & (made | eaten), right & (made | eaten)
            if left and right and bool(tl) != bool(tr) and (tl or tr & eaten):
                got.append((rid, left, right))
        if not got:
            break
        for rid, left, right in got:
            out.add(rid)
            eaten |= left
            made |= right
    return out
