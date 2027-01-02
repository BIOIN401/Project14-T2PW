"""Off-route quoted steps (job 46, ERRORS.md D10): a quoted step the model called a neighbour, that touches nothing on the route.

A paper about the target organism also describes steps of other pathways (galactose: the UDP-uronic-acid steps r7 to r13). The organism
gates do not catch them, the organism is right. A step becomes `possible` (dashed, left out of the SBML, a note and a flag check) when ALL hold:
- the model labelled it a neighbour (scope "neighbour", after route_scope has moved the ones that lead to the target to core), it is solid
  (stated or filled), no step it sums up or is summed by is involved, and its evidence is paper or Rhea only. A step that KEGG or Reactome
  also holds is left to the database gates; a Rhea record has no pathway, so it says nothing about where a step belongs (job 94);
- the route is the target compound plus every solid core step. The graph joins the main compounds of each solid step. A currency or side
  compound, a GUARD compound (job 41) and a hub (used by HUB or more solid steps, the target itself excepted) join nothing;
- none of the step's remaining main compounds is in the same piece of that graph as the route.
A step whose compounds are all hubs or currency cannot be judged and stays. A pathway whose name is not a compound (Glycolysis) has the solid core steps alone as its route; with no core step either, nothing is changed.
"""
from __future__ import annotations

import re

from ..build.merge import name_key
from ..inputs.target import target_of
from ..lookup.kegg_split import GUARD
from ..model import Pathway
from ..vendor.currency import is_currency
from .shape import HUB


_FORM = re.compile(r"^(?:(?:l|d|dl|rac|alpha|beta|gamma|delta|epsilon|α|β|γ|δ|ε|cis|trans|\((?:\d+)?[rsez,+\-]*(?:\d+[rsez],?)*\)|\d+[a-z]?(?:,\d+[a-z]?)*)-)+")


def _goal(pw: Pathway) -> set[str]:
    """The compound named as the target; job 445: and its forms, a compound's primary name that is the target behind stereo, Greek
    or position prefixes only (gamma-tocopherol for tocopherol). The target keeps its own prefix (beta-alanine is not alanine);
    a class, a longer name (tocopherolquinone, UDP-glucose) or a synonym is not a form."""
    key = lambda s: name_key(s.strip().casefold())  # noqa: E731
    plain = lambda s: key(re.sub(r"^(l|d|dl)-", "", s.strip().casefold()))  # noqa: E731
    wanted = {plain(t) for t in target_of(pw.name).split(" and ") if t.strip()}
    return {c.id for c in pw.compounds if wanted & {plain(x) for x in [c.name, *c.synonyms]}
            or not c.is_class and wanted & {key(_FORM.sub("", c.name.strip().casefold()))}}


def main_compounds(pw: Pathway, r, goal: set, uses: dict) -> set[str]:
    """The step's compounds that can join it to another step: no side, currency, GUARD or hub compound (the target excepted)."""
    out = set()
    for p in r.inputs + r.outputs:
        c = pw.compound(p.ref)
        if c is None or c.side or is_currency(c.name, kegg=c.kegg):
            continue
        if c.id not in goal and (c.kegg in GUARD or uses.get(c.id, 0) >= HUB):
            continue
        out.add(c.id)
    return out


def off_route(pw: Pathway) -> dict[str, str]:
    """{step id: why} for the steps the text above makes possible. Changes nothing."""
    goal = _goal(pw)
    solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
    if not solid:
        return {}
    uses: dict[str, int] = {}
    for r in solid:
        for p in r.inputs + r.outputs:
            uses[p.ref] = uses.get(p.ref, 0) + 1

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    mains = {r.id: main_compounds(pw, r, goal, uses) for r in solid}
    for ms in mains.values():
        for m in ms:
            parent[find(m)] = find(next(iter(ms)))
    route = {find(g) for g in goal if g in parent} | {find(m) for r in solid if r.scope != "neighbour" for m in mains[r.id]}
    if not route:
        return {}
    summed = {i for r in pw.reactions for i in r.summary_of}
    out: dict[str, str] = {}
    for r in solid:
        if r.scope != "neighbour" or r.id in summed or not mains[r.id] or any(find(m) in route for m in mains[r.id]):
            continue
        if r.evidence and all(e.kind == "paper" or e.db == "Rhea" for e in r.evidence):
            names = ", ".join(sorted(pw.compound(m).name for m in mains[r.id]))[:120]
            out[r.id] = (f"the model labelled it a neighbour step, and its compounds ({names}) join neither the target nor any core step "
                         "except through currency, hub or shared compounds, so it is part of another pathway")
    return out


def run(pw: Pathway) -> None:
    for sid, why in off_route(pw).items():
        pw.by_id()[sid].status = "possible"
        pw.add_check("off_route", sid, "flag", "rule", why)
        pw.note(sid, "warn", f"Made possible: {why}. It stays in the data, drawn dashed, and is left out of the SBML.")
