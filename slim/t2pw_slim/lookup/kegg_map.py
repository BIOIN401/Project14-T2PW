"""Which reactions of a KEGG map lie on a route to the target (job 18).

A map is undirected, so its reactions are only `possible`. The ones that lead to the target can be promoted:
start from reactions with the target among their products, then take reactions that make a substrate of a taken one.
KEGG's own direction of each equation is kept; a reaction that only makes the target when read backwards is not taken.
A reaction whose consumed side is all currency after the skip (MAT, R00177: Pi + PPi + SAM) is not taken either.
"""
from __future__ import annotations

BACK = 4  # steps back from the target
DEPTH = 2  # job 29: hops from the solid steps that a map reaction may be chained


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


def grow(eqs: dict, made: set[str], eaten: set[str], skip: set[str], allowed: set[str]) -> dict[str, bool]:
    """Job 29: the rest of a map, chained to solid steps. ``made`` and ``eaten`` are the compound ids (KEGG) that stated or
    filled steps make and use. A reaction of ``allowed`` that shares a compound outside ``skip`` with them is taken, turned
    so that the compound a solid step only makes is its substrate and one a solid step only uses is its product (a compound
    both made and used decides nothing: KEGG's direction stays), and its own compounds join the chain. {reaction id: True when KEGG wrote it the other way round}."""
    made, eaten, out = set(made), set(eaten), {}
    for _ in range(DEPTH):  # one hop per round: every reaction is judged against the chain as the round began
        got = {}
        for rid in sorted(allowed - out.keys()):
            left, right = ({c for c, _ in side} - skip for side in eqs[rid])
            role = lambda cs: sum((c in made and c not in eaten) - (c in eaten and c not in made) for c in cs)  # noqa: E731  +: a solid step makes it
            if left and right and (left | right) & (made | eaten):
                got[rid] = role(left) < role(right), left, right
        if not got:
            break
        for rid, (flip, left, right) in got.items():
            out[rid] = flip
            eaten |= right if flip else left
            made |= left if flip else right
    return out
