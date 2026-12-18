"""Gap finder: one Check per gap. Never fills or drops anything.
# Rewritten from the six gap kinds of src/t2pw/service/final_payload_router.py at 7d6d9dce; the routing is not ported.
# Kinds: missing_id, missing_participant, missing_step, missing_place, missing_direction, unsourced.
"""
from __future__ import annotations

from ..model import Pathway


def _gap(pw: Pathway, about: str, verdict: str, source: str, detail: str, kind: str = "") -> None:
    """One Check per gap kind and element. The kind goes in Check.field, because add_check keeps one Check per
    (name, about, field) and the kinds of one step would otherwise replace each other."""
    pw.add_check("gaps", about, verdict, source, detail, field=kind or detail.split(":")[0])


def run(pw: Pathway) -> None:
    rhea_added = {c for v in (pw.run.get("rhea_added") or {}).values() for c in v}
    # 1. missing_id: an element with no database id at all
    for c in pw.compounds:
        if not any([c.chebi, c.kegg, c.hmdb, c.pubchem, c.pathbank, c.cas, c.drugbank]):
            _gap(pw, c.id, "flag", "rule", "missing_id: no database id found; kept because the paper states it")
    for p in pw.proteins:
        if not (p.uniprot or p.ncbi_gene or p.pathbank or p.members):
            _gap(pw, p.id, "flag", "rule", "missing_id: no UniProt or gene id found")
    # 2. missing_participant: a stated step with an empty side or no main compound on a side
    for r in pw.reactions:
        for side, parts in (("input", r.inputs), ("output", r.outputs)):
            if not parts:
                _gap(pw, r.id, "flag", "rule", f"missing_participant: the step has no {side}", f"missing_participant_{side}")
            elif all((c := pw.compound(x.ref)) is not None and c.side for x in parts):
                _gap(pw, r.id, "flag", "rule", f"missing_participant: only side molecules as {side}", f"missing_participant_{side}")
    # 3. missing_step: a main output that nothing uses and that no later step starts from, between two steps
    produced = {x.ref for r in pw.reactions for x in r.outputs}
    consumed = {x.ref for r in pw.reactions for x in r.inputs} | {c for t in pw.transports for c in t.cargo}
    for r in pw.reactions:
        if not r.enzymes and r.status == "stated" and not r.summary_of:
            _gap(pw, r.id, "flag", "rule", "missing_step: no enzyme named for this step")
    starts = [x.ref for r in pw.reactions for x in r.inputs if x.ref not in produced
              and (c := pw.compound(x.ref)) is not None and not c.side]
    if len(set(starts)) > 3:
        _gap(pw, "pathway", "flag", "rule",
                     f"missing_step: {len(set(starts))} main inputs are not made by any step, so the chain may be broken")
    # 4. missing_place: a step with no place, or a compound used in two places with no transport between them
    for r in pw.reactions:
        if not r.place:
            _gap(pw, r.id, "flag", "rule", "missing_place: no place stated for this step")
        elif r.place_from:
            _gap(pw, r.id, "flag", "rule", f"missing_place: no place stated for this step; the place is from {r.place_from}")
        elif r.place_inferred:
            _gap(pw, r.id, "flag", "rule",
                         "missing_place: no place stated for this step; drawn in the place of the steps next to it")
    places_of: dict[str, set] = {}
    for r in pw.reactions:
        for x in r.inputs + r.outputs:
            if r.place:
                places_of.setdefault(x.ref, set()).add(r.place)
    moved = {(c, t.from_place, t.to_place) for t in pw.transports for c in t.cargo}
    for cid, places in places_of.items():
        c = pw.compound(cid)
        if len(places) > 1 and c is not None and not c.side and not any(m[0] == cid for m in moved):
            _gap(pw, cid, "flag", "rule",
                         "missing_place: used in " + ", ".join(sorted(places)) + " with no transport between them")
    # 5. missing_direction
    for r in pw.reactions:
        if r.reversible is None and r.status != "possible":
            _gap(pw, r.id, "unknown", "rule", "missing_direction: the paper does not say if the step is reversible")
    # 6. unsourced: no evidence of any kind, or added from Rhea only (reported, not an error)
    for el in pw.compounds + pw.proteins + pw.reactions + pw.transports:
        if not el.evidence:
            _gap(pw, el.id, "flag", "rule", "unsourced: no paper, database or common-sense source recorded")
        elif el.id in rhea_added and not any(e.kind == "paper" for e in el.evidence):
            _gap(pw, el.id, "pass", "rhea", "filled from Rhea; the paper does not name it", "unsourced")
    _ = consumed  # kept for a later dead-end check
