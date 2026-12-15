"""Rhea checks, read from the matches the Rhea fill-in stored (pw.run["rhea_matches"]). Flag only.
# Ported as checks from src/t2pw at 7d6d9dce:
# rhea_balance   service/final_payload_reactions.py balance verdict (rhea "balanced" flag)
# rhea_direction service/final_payload_reactions.py orientation vs paper reversible
# rhea_fit       service/final_payload_reactions.py _fit / D-111 wrong-side guard
# rhea_enzyme    service/final_payload_reactions.py rhea uniprot/ec query provenance
"""
from __future__ import annotations

from ..model import Pathway


def run(pw: Pathway) -> None:
    matches = pw.run.get("rhea_matches") or {}
    tried = set(pw.run.get("rhea_tried") or [])
    for r in pw.reactions:
        m = matches.get(r.id)
        if not m:
            if r.id in tried:
                see = any(c.name == "rhea_enzyme_expects" and c.about == r.id for c in pw.checks)
                pw.add_check("rhea_fit", r.id, "flag", "rhea", "Rhea was searched and no entry fits this step"
                             + ("; rhea_enzyme_expects says what the enzyme's record holds" if see else ""))
            elif r.status != "possible" and not r.summary_of:
                pw.add_check("rhea_fit", r.id, "unknown", "rhea", "Rhea was not searched for this step")
            continue
        pw.add_check("rhea_fit", r.id, "pass", "rhea", f"{m.get('rhea_id')} fits: {m.get('equation', '')}", field="rhea")
        bal = m.get("balanced")
        pw.add_check("rhea_balance", r.id, "pass" if bal else ("unknown" if bal is None else "flag"), "rhea",
                     "Rhea marks the reaction balanced" if bal else "Rhea does not mark the reaction balanced", field="rhea")
        orient = m.get("orientation")
        if r.reversible is False and orient == "reverse":
            pw.add_check("rhea_direction", r.id, "flag", "rhea",
                         "the paper's direction is the reverse of the Rhea equation; Rhea master records are undirected, so check by hand")
        else:
            pw.add_check("rhea_direction", r.id, "pass", "rhea", f"orientation {orient or 'forward'}")
        how = m.get("query") or ""
        if r.enzymes:
            if how.startswith("uniprot:") or how.startswith("ec:"):
                pw.add_check("rhea_enzyme", r.id, "pass", "rhea", f"found through the enzyme ({how})")
            else:
                pw.add_check("rhea_enzyme", r.id, "flag", "rhea",
                             "found through the compounds only; Rhea does not link it to the named enzyme")
