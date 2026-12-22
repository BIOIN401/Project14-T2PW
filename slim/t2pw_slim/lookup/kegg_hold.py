"""Two KEGG reactions the product owner ruled on (job 36, ERRORS.md A18 and A22).

NEVER_SOLID  R00220 (cysteine): KEGG writes serine <=> pyruvate + NH3, and the run had it as pyruvate + NH3 -> serine, the serine
             breakdown run backwards. A step that cites it is `possible` (dashed, not in the SBML), whatever its evidence. The frame
             keeps it out of the gene-backed set, connect and promote skip it, and ``hold`` turns any that got through (the search loop).
REVERSED     R02287 (folate): KEGG writes 5-formimino-THF + Glu <=> THF + FIGLU; the pathway runs THF + FIGLU -> 5-formimino-THF + Glu,
             the biosynthetic direction, the way R00936 is held (A16). The frame turns it when it adds it; ``hold`` turns any other step.
Nothing is deleted. R00220 is dashed even when the paper states it (repair round); a paper's step keeps its direction for R02287.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

NEVER_SOLID = {"R00220": "KEGG R00220 (serine <=> pyruvate + NH3) is the serine breakdown run backwards when it makes serine, so it is only possible and stays out of the SBML (product owner ruling)"}
REVERSED = {"R02287": "KEGG writes R02287 as 5-formimino-THF + Glu -> THF + FIGLU; it runs THF + N-formimino-L-glutamate -> 5-formimino-THF + Glu, the biosynthetic direction (product owner ruling)"}

OXYGENASE = re.compile(r"1\.(\d+\.3|1[34])\.")  # EC 1.x.3 oxidases and EC 1.13 / 1.14 oxygenases: every one of them eats O2


def unchemical(made: set, ecs: set) -> bool:
    """A step that makes (KEGG ids ``made``) water from an EC 3 hydrolase, or oxygen from an oxidase or oxygenase, runs against its enzyme class
    (job 56, ERRORS.md A39). The one check of orient (a turn), kegg_link (a flip), the frame and kegg_promote (a written direction)."""
    return ("C00001" in made and any(x.startswith("3.") for x in ecs)) or ("C00007" in made and any(OXYGENASE.match(x) for x in ecs))


def hold(pw: Any, f: Any) -> dict:
    """Apply both rulings to every step that cites one of the reactions, whatever put it there. Records run["kegg_hold"].
    R00220 first and with no network: a step that cites it is `possible` whatever its evidence (a paper quote or a common_sense note too);
    then R02287, which needs KEGG's equation, so an outage leaves it as it was and a warning."""
    from .http import FetchError
    from .kegg_parse import entries, equation
    from .kegg_promote import _kegg_ids  # here, not at the top: kegg.py imports this file
    out: dict = {"demoted": [], "turned": []}
    pw.run["kegg_hold"] = out
    cites = [(r, {e.accession for e in r.evidence if e.db == "KEGG"}) for r in pw.reactions]
    for r, ids in cites:
        if ids & NEVER_SOLID.keys() and r.status != "possible":
            r.status = "possible"
            pw.note(r.id, "info", NEVER_SOLID[sorted(ids & NEVER_SOLID.keys())[0]] + ".")
            out["demoted"].append(r.id)
    turn = [(r, ids) for r, ids in cites if ids & REVERSED.keys() and all(e.kind == "db" for e in r.evidence)]  # a paper's own step keeps its direction
    if not turn:
        return out
    try:
        rn = entries(f, "rn", sorted(REVERSED))
    except FetchError as e:
        pw.note("pathway", "warn", f"KEGG hold: KEGG could not be reached ({e}), so R02287 was not turned.")
        return out
    for r, ids in turn:
        for rid in sorted(ids & REVERSED.keys()):
            lf, rt = equation(" ".join(rn.get(rid, {}).get("EQUATION", [])))
            (_, a), (_, b) = _kegg_ids(pw, r.inputs), _kegg_ids(pw, r.outputs)
            if a and b and a <= {c for c, _ in lf} and b <= {c for c, _ in rt}:  # it runs the way KEGG writes it: turn it
                r.inputs, r.outputs, r.reversible = r.outputs, r.inputs, None
                r.evidence = [dataclasses.replace(e, note=(e.note or "") + "; direction turned: " + REVERSED[rid]) if e.accession == rid else e for e in r.evidence]
                pw.note(r.id, "info", REVERSED[rid] + ".")
                out["turned"].append(r.id)
    return out
