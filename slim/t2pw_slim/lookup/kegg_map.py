"""Which reactions of a KEGG map lie on a route to the target (job 18).

A map is undirected, so its reactions are only `possible`. The ones that lead to the target can be promoted:
start from reactions with the target among their products, then take reactions that make a substrate of a taken one.
"""
from __future__ import annotations

BACK = 4  # steps back from the target


def on_route(eqs: dict, targets: set[str], skip: set[str], allowed: set[str]) -> dict[str, bool]:
    """{reaction id: True when its KEGG equation has to be turned round to read toward the target}.
    eqs: {id: (left, right)} as ``kegg.equation`` gives them; targets and skip are compound ids (skip: cofactors and
    other currency, which would pull in every reaction); allowed: the reactions the organism has a gene for."""
    need, got = set(targets), {}
    for _ in range(BACK):
        step = {}
        for rid in sorted(allowed - got.keys()):
            left, right = ({c for c, _ in side} - skip for side in eqs[rid])
            if right & need and not left & need:
                step[rid] = (False, left)
            elif left & need and not right & need:
                step[rid] = (True, right)
        got.update({rid: flip for rid, (flip, _) in step.items()})
        need |= {c for _, subs in step.values() for c in subs}
    return got
