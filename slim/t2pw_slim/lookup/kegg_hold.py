"""Two KEGG reactions the product owner ruled on (job 36, ERRORS.md A18 and A22).

NEVER_SOLID  R00220 (cysteine): KEGG writes serine <=> pyruvate + NH3, and the run had it as pyruvate + NH3 -> serine, the serine
             breakdown run backwards. A step that cites it is `possible` (dashed, not in the SBML) unless the paper states it. The frame
             keeps it out of the gene-backed set, connect and promote skip it, and ``hold`` turns any that got through (the search loop).
REVERSED     R02287 (folate): KEGG writes 5-formimino-THF + Glu <=> THF + FIGLU; the pathway runs THF + FIGLU -> 5-formimino-THF + Glu,
             the biosynthetic direction, the way R00936 is held (A16). The frame turns it when it adds it; ``hold`` turns any other step.
Nothing is deleted. A step the paper states keeps its status and direction.
"""
from __future__ import annotations

import dataclasses
from typing import Any

NEVER_SOLID = {"R00220": "KEGG R00220 (serine <=> pyruvate + NH3) is the serine breakdown run backwards when it makes serine, so it is only possible and stays out of the SBML (product owner ruling)"}
REVERSED = {"R02287": "KEGG writes R02287 as 5-formimino-THF + Glu -> THF + FIGLU; it runs THF + N-formimino-L-glutamate -> 5-formimino-THF + Glu, the biosynthetic direction (product owner ruling)"}


def hold(pw: Any, f: Any) -> dict:
    """Apply both rulings to every step that cites one of the reactions, whatever put it there. Records run["kegg_hold"]."""
    from .kegg_parse import entries, equation
    from .kegg_promote import _kegg_ids  # here, not at the top: kegg.py imports this file
    out: dict = {"demoted": [], "turned": []}
    pw.run["kegg_hold"] = out
    steps = [(r, {e.accession for e in r.evidence if e.db == "KEGG"}) for r in pw.reactions]
    steps = [(r, ids) for r, ids in steps if ids & (NEVER_SOLID.keys() | REVERSED.keys()) and all(e.kind == "db" for e in r.evidence)]
    if not steps:
        return out
    rn = entries(f, "rn", sorted(REVERSED))
    for r, ids in steps:
        if ids & NEVER_SOLID.keys() and r.status != "possible":
            r.status = "possible"
            pw.note(r.id, "info", NEVER_SOLID[sorted(ids & NEVER_SOLID.keys())[0]] + ".")
            out["demoted"].append(r.id)
        for rid in sorted(ids & REVERSED.keys()):
            lf, rt = equation(" ".join(rn.get(rid, {}).get("EQUATION", [])))
            (_, a), (_, b) = _kegg_ids(pw, r.inputs), _kegg_ids(pw, r.outputs)
            if a and b and a <= {c for c, _ in lf} and b <= {c for c, _ in rt}:  # it runs the way KEGG writes it: turn it
                r.inputs, r.outputs, r.reversible = r.outputs, r.inputs, None
                r.evidence = [dataclasses.replace(e, note=(e.note or "") + "; direction turned: " + REVERSED[rid]) if e.accession == rid else e for e in r.evidence]
                pw.note(r.id, "info", REVERSED[rid] + ".")
                out["turned"].append(r.id)
    return out
