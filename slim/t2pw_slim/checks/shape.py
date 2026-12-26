"""Three post-checks from job 27 (ERRORS.md D3, G1, H4). They flag, or fix a label; no element is dropped or re-id'd.

D3  ``transporter_is_enzyme``: a protein drawn as a transporter that has an EC number or an enzyme name and no transporter word.
    Flag only: moving the step off the transports needs the reaction, which the paper may not give.
G1  ``route_scope``: a step the model labelled "neighbour" that lies on the route to the pathway's target is core. The route
    is followed back from the target through main, non-hub compounds; a compound that five or more steps use is a hub and
    is not followed (glutamate would make everything core). The label is changed to core, with a note and a check.
H4  ``junk_name``: a compound or protein name with an unclosed bracket, a cut-off end (a trailing "-" is chemistry: EC 1.4.2.-, CH3COO-), or only a bracketed short form.
"""
from __future__ import annotations

import re

from ..build.merge import name_key
from ..inputs.target import target_of
from ..model import Pathway

TRANSPORT_WORD = re.compile(r"(?i)transporter|carrier|channel|permease|exchanger|symporter|antiporter|uniporter|porter\b|pump|"
                            r"atpase|translocase|translocator|importer|exporter|efflux|uptake|aquaporin|facilitator")
ENZYME_WORD = re.compile(r"(?i)(dehydrogenase|reductase|oxidase|kinase|synthase|synthetase|transferase|hydrolase|lyase|"
                         r"isomerase|ligase|mutase|epimerase|decarboxylase|phosphatase|hydroxylase|oxygenase|esterase|"
                         r"dioxygenase|aminotransferase|cyclase|desaturase)\b")
HUB = 5  # steps that use a compound before it is a hub


def transporter_is_enzyme(pw: Pathway) -> None:
    for t in pw.transports:
        bad = []
        for pid in t.transporters:
            p = pw.protein(pid)
            if p is not None and not TRANSPORT_WORD.search(p.name) and (p.ec or ENZYME_WORD.search(p.name)):
                bad.append(f'{p.name}{" (EC " + ", ".join(p.ec) + ")" if p.ec else ""}')
        if bad:
            pw.add_check("transporter_is_enzyme", t.id, "flag", "rule",
                         "drawn as a transporter, but " + "; ".join(bad) + " looks like an enzyme, not a transporter")


def junk_name(pw: Pathway) -> None:
    for el in pw.compounds + pw.proteins:
        n = el.name.strip()
        why = None
        if n.count("(") != n.count(")") or n.count("[") != n.count("]"):
            why = "an unclosed bracket"
        elif re.fullmatch(r"[\(\[][^\)\]]{1,8}[\)\]]", n):
            why = "only a bracketed short form"
        elif n.endswith((",", "(", "[")) or n in ("", "-"):
            why = "it ends where a name is cut off"
        if why:
            pw.add_check("junk_name", el.id, "flag", "rule", f'"{n}": {why}')


def route_scope(pw: Pathway) -> None:
    """Set scope "core" on a neighbour step that leads to the target (see the module text)."""
    wanted = {name_key(re.sub(r"^(l|d|dl)-", "", t.strip())) for t in target_of(pw.name).split(" and ") if t.strip()}
    goal = {c.id for c in pw.compounds if wanted & {name_key(re.sub(r"^(l|d|dl)-", "", x)) for x in [c.name, *c.synonyms]}}
    if not goal:
        return
    uses: dict[str, int] = {}
    for r in pw.reactions:
        for p in r.inputs + r.outputs:
            uses[p.ref] = uses.get(p.ref, 0) + 1

    def main(parts) -> set[str]:
        return {p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side}

    def follow(parts) -> set[str]:  # only a compound with a ChEBI or KEGG id carries the route on (not a FeIV=O intermediate)
        return {x for x in main(parts) if (pw.compound(x).chebi or pw.compound(x).kegg) and uses.get(x, 0) < HUB}
    need, core = set(goal), {r.id for r in pw.reactions if r.scope != "neighbour" and r.status != "possible"}
    changed = True
    while changed:
        changed = False
        for r in pw.reactions:
            if r.scope != "neighbour" or r.id in core or r.status == "possible":
                continue
            if main(r.outputs) & need:  # it makes the target, or something a step on the route uses
                core.add(r.id)
                r.scope = "core"
                pw.add_check("route_scope", r.id, "flag", "rule", "the model labelled this step a neighbour of the pathway, but it "
                             "leads to the target, so it is core")
                pw.note(r.id, "info", "Labelled a neighbour step by the model; it lies on the route to the target, so it is core.")
                need |= follow(r.inputs)
                changed = True
        for r in pw.reactions:  # core steps already on the route extend it through their own inputs
            if r.id in core and main(r.outputs) & need:
                new = follow(r.inputs) - need
                if new:
                    need |= new
                    changed = True
