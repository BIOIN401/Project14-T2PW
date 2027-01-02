"""Rhea by EC number for a named enzyme that no step uses (job 17, repair round).

A protein the extraction kept, usually as the target of a regulation, can have an EC number and no step. The step is
taken from Rhea only when the answer is sure, so most proteins end in a note that lists the candidates.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..model import Evidence, Participant, Pathway, Protein, Reaction
from . import sources as S
from .http import FetchError
from .rhea import _compound_for, _ids, _side_ids, not_reached
from ..vendor.currency import is_currency


def ec_source(p: Protein) -> Optional[str]:
    """Where the protein's EC numbers can be trusted from, or None. An orphan protein's EC comes from the paper (no
    UniProt match) or from UniProt. A UniProt match counts only when it is exact: a given accession, a gene symbol in the
    organism, its EC in the organism (one reviewed entry), or a name search with score 1.0. A fuzzy name match once gave "pyruvate dehydrogenase" the EC of its kinase."""
    ups = [e for e in p.evidence if e.db == "UniProt" and not (e.note or "").startswith("also called")]
    if not ups:
        return "the paper"
    exact = [e for e in ups if e.note in ("accession", "gene symbol in organism", "name search, score 1.0",
                                   "its EC in organism")]
    return f"UniProt {exact[0].accession} ({exact[0].note})" if exact else None


def fill_enzymes(pw: Pathway, f: Any) -> None:
    """A named enzyme with a trusted EC number that no step uses gets its step from Rhea. Only when exactly one Rhea
    record of that EC shares a main compound (ChEBI) with the pathway, the pathway's own steps say which way it runs (it
    uses what a step makes, or makes what a step uses), every part has a ChEBI id, and no step of ours already has the
    record's reaction in either direction. Otherwise a note lists the records. The step is `filled`, cites the record,
    the EC and where the EC came from, and names the enzyme. No paper step is touched."""
    families = pw.run.get("chebi_families") or {}
    used = {e for r in pw.reactions for e in r.enzymes} | {e for t in pw.transports for e in t.transporters}
    mains = [c for c in pw.compounds if not c.side]
    made = {p.ref for r in pw.reactions for p in r.outputs}
    eaten = {p.ref for r in pw.reactions for p in r.inputs}
    role = lambda c: (c in made and c not in eaten) - (c in eaten and c not in made)  # noqa: E731  +1: a step makes it
    missed, err = [], ""
    for p in [x for x in pw.proteins if x.id not in used]:
        ecs = [e for e in p.ec if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", e)]
        src = ec_source(p)
        if ecs and not src:
            pw.note(p.id, "info", f'"{p.name}" has no step and its EC number(s) {", ".join(ecs)} come from a UniProt entry '
                    "that was matched by name only, so Rhea was not asked.")
            continue
        for ec in ecs:
            if any(ec in r.ec for r in pw.reactions):
                continue  # a step already carries this EC
            try:
                got = S.rhea_all(f, f"ec:{ec}")
            except FetchError as e:
                missed.append(f"{p.name} (EC {ec})")
                err = str(e)
                continue
            if got is None:
                pw.note(p.id, "info", f'"{p.name}" (EC {ec}) has no step; Rhea gave no answer, so no step was added.')
                continue
            hits = [h for h in got if h.get("left") and h.get("right")]
            shared = []  # (record, our compounds on its left, ... on its right)
            for h in hits:
                sides = [{c.id for c in mains if _ids(c, families) & {i for i in _side_ids(h[k]) if i}} for k in ("left", "right")]
                if sides[0] | sides[1]:
                    shared.append((h, *sides))
            if len(shared) == 1:
                h, left, right = shared[0]
                turn = sum(role(c) for c in left) - sum(role(c) for c in right)  # > 0: the left side is what a step makes
                have = next((r.id for r in pw.reactions if r.rhea == h["rhea_id"]), None) or next(
                    (r.id for r in pw.reactions if left and right and any(  # the same reaction, either way round
                        left <= {x.ref for x in a} and right <= {x.ref for x in b} for a, b in ((r.inputs, r.outputs), (r.outputs, r.inputs)))), None)
                generic = any(i is None and not is_currency(x.get("name") or "")  # a part with no ChEBI id ("an acceptor")
                              for k in ("left", "right") for x, i in zip(h[k], _side_ids(h[k])))
                if turn and not have and not generic:
                    ins, outs = (h["left"], h["right"]) if turn > 0 else (h["right"], h["left"])
                    ev = Evidence(kind="db", db="Rhea", accession=h["rhea_id"],
                                  note=f"Rhea {h['rhea_id']}, EC {ec} (EC from {src})")
                    part = lambda xs: [Participant(ref=_compound_for(pw, x, families, h["rhea_id"]).id,  # noqa: E731
                                                   coef=float(x["coef"]) if x.get("coef") else None) for x in xs]
                    r = Reaction(id=pw.next_id("r"), inputs=part(ins), outputs=part(outs), enzymes=[p.id], status="filled" if pw.taxon else "possible",  # job 117
                                 rhea=h["rhea_id"], ec=[ec], evidence=[ev])
                    pw.reactions.append(r)
                    pw.run.setdefault("rhea_ec_fill", {})[r.id] = {"protein": p.id, "ec": ec, "rhea": h["rhea_id"], "ec_from": src}
                    pw.note(r.id, "info", f'Added from Rhea: "{p.name}" is named with EC {ec} (from {src}) but had no step; '
                            f"{h['rhea_id']} is the only Rhea record of that EC that shares a main compound with the pathway."
                            + ("" if pw.taxon else " The organism has no taxon id, so it is only possible."))
                    continue
                why = (f"{have} already has this reaction" if have else "the record has a generic part with no ChEBI id" if generic
                       else "the pathway's steps do not say which way it runs")
            else:
                why = f"{len(shared)} Rhea records of that EC share a main compound with the pathway" if shared else (
                    f"none of its {len(hits)} Rhea records shares a main compound with the pathway")
            pw.note(p.id, "info", f'"{p.name}" (EC {ec}) has no step; no Rhea step was added: {why}'
                    + (": " + ", ".join(f"{h['rhea_id']} ({h['equation']})" for h, *_ in shared[:6]) if shared else "") + ".")
    not_reached(pw, "enzyme(s) with no step, so none was added", missed, err)
