"""Which reactions of a KEGG map lie on a route to the target (job 18).

A map is undirected, so its reactions are only `possible`. The ones that lead to the target can be promoted:
start from reactions with the target among their products, then take reactions that make a substrate of a taken one.
KEGG's own direction of each equation is kept; a reaction that only makes the target when read backwards is not taken.
A reaction whose consumed side is all currency after the skip (MAT, R00177: Pi + PPi + SAM) is not taken either.
"""
from __future__ import annotations

BACK = 4  # steps back from the target


def on_route(eqs: dict, targets: set[str], skip: set[str], allowed: set[str]) -> set[str]:
    """The reaction ids on a route to the targets.
    eqs: {id: (left, right)} as ``kegg.equation`` gives them; targets and skip are compound ids (skip: cofactors and
    other currency, which would pull in every reaction); allowed: the reactions the organism has a gene for."""
    need, got = set(targets), set()
    for _ in range(BACK):
        step = {}
        for rid in sorted(allowed - got):
            left, right = ({c for c, _ in side} - skip for side in eqs[rid])
            if left and right & need and not left & need:  # left empty after the skip (R00177: Pi + PPi + SAM): no real substrate
                step[rid] = left
        got |= step.keys()
        need |= {c for subs in step.values() for c in subs}
    return got
