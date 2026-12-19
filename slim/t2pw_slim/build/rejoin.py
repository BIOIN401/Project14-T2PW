"""Joins that need what the lookups learned (job 27): ERRORS.md C4 (the step half), C1 and C3. Runs once, after the database lookups.

Only true duplicates join, and nothing is lost: the joined element keeps every name, id, quote, enzyme and note of both.
1. C4: the compounds that share a ChEBI id were already joined by lookup/compounds.py ``remerge_same_ids`` (not for a class
   entry), but the steps that became equal through it stayed two. So:
2. Two steps with the same main inputs, main outputs and place are one step (the rule of build/merge.py), and so
   are two transports with the same cargo and places.
3. C3: a step with no place and one step with the same main inputs and outputs and a place: one step when it is the only
   candidate (the paper said the place once).
4. C1: a step whose molecules are all among those of a fuller step (inputs in its inputs, outputs in its outputs), with the
   same place or none, and that names no enzyme the fuller step lacks, is the short form of it: it joins the fuller one.
   Two steps that each have an enzyme of their own stay apart (ascorbate R10 and R11), and so do different places
   (benzaldehyde R5 and R6).
Every join is written to ``pw.run["rejoined"]`` and as a note on the kept element.
"""
from __future__ import annotations

from ..model import Pathway


# C2: a place inside another one is compatible with it (only the short-copy rule C1 uses this; two steps in the two
# places are not joined by the other rules)
INSIDE = {"mitochondrial_inner_membrane": "mitochondrion", "mitochondrial_intermembrane_space": "mitochondrion",
          "chloroplast_stroma": "plastid", "chloroplast_outer_membrane": "plastid", "chloroplast_inner_membrane": "plastid",
          "chloroplast_envelope": "plastid", "plastid_envelope": "plastid", "thylakoid": "plastid",
          "er_membrane": "endoplasmic_reticulum"}


def _place_ok(short, full) -> bool:
    return short in (None, full) or INSIDE.get(full) == short or INSIDE.get(short) == full


def _uniq(xs: list) -> list:
    out: list = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def _fold_ev(keep: list, new: list) -> None:
    for e in new:
        if e not in keep:
            keep.append(e)


def _repoint_notes_checks(pw: Pathway, old: str, new: str) -> None:
    for n in pw.notes:
        if n.about == old:
            n.about = new
    seen = {(c.name, c.about, c.field, c.verdict, c.detail) for c in pw.checks if c.about == new}
    keep = []
    for c in pw.checks:
        if c.about == old:
            c.about = new
            key = (c.name, c.about, c.field, c.verdict, c.detail)
            if key in seen:
                continue  # the same verdict twice: one stays
            seen.add(key)
        keep.append(c)
    pw.checks[:] = keep


# ---------------------------------------------------------------- steps

def _main(pw: Pathway, parts) -> frozenset[str]:
    out = {p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side}
    return frozenset(out or {p.ref for p in parts})


def _absorb(pw: Pathway, keep, drop) -> None:
    """``drop`` joins ``keep``: molecules, enzymes, ECs, evidence, status and scope, and everything that pointed at it."""
    for mine, theirs in ((keep.inputs, drop.inputs), (keep.outputs, drop.outputs)):
        have = {p.ref: p for p in mine}
        for p in theirs:
            if p.ref not in have:
                mine.append(p)
            elif have[p.ref].coef is None and p.coef is not None:
                have[p.ref].coef = p.coef
    keep.enzymes[:] = _uniq(keep.enzymes + drop.enzymes)
    keep.ec[:] = _uniq(keep.ec + drop.ec)
    _fold_ev(keep.evidence, drop.evidence)
    if keep.reversible is None:
        keep.reversible = drop.reversible
    if keep.place is None and drop.place is not None:
        keep.place, keep.place_inferred, keep.place_from = drop.place, drop.place_inferred, drop.place_from
    if keep.rhea is None:
        keep.rhea = drop.rhea
    rank = {"stated": 0, "filled": 1, "possible": 2}
    if rank[drop.status] < rank[keep.status]:
        keep.status = drop.status
    if drop.scope == "core":
        keep.scope = "core"
    for g in pw.regulations:
        if g.target == drop.id:
            g.target = keep.id
    for r in pw.reactions:
        r.summary_of[:] = _uniq([keep.id if x == drop.id else x for x in r.summary_of])
    _repoint_notes_checks(pw, drop.id, keep.id)
    pw.reactions.remove(drop)


def _joins(pw: Pathway) -> list[tuple]:
    """(keep, drop, why) for the first join the rules find, else []."""
    rx = pw.reactions
    key = {r.id: (_main(pw, r.inputs), _main(pw, r.outputs)) for r in rx}
    for i, a in enumerate(rx):
        for b in rx[i + 1:]:
            if key[a.id] == key[b.id] and a.place == b.place:
                return [(a, b, "the same main molecules and place")]
    for a in rx:  # C3: no place on one, and one candidate with a place
        if a.place is None and not a.summary_of:
            cands = [b for b in rx if b is not a and b.place is not None and key[b.id] == key[a.id]]
            if len(cands) == 1 and not [b for b in rx if b is not a and b.place is None and key[b.id] == key[a.id]]:
                return [(cands[0], a, "the same main molecules; this copy gave no place and only one step could match")]
    for a in rx:  # C1: the short copy of a fuller step
        ai, ao = (set(p.ref for p in a.inputs), set(p.ref for p in a.outputs))
        for b in rx:
            if b is a or b.summary_of or a.summary_of:
                continue
            bi, bo = (set(p.ref for p in b.inputs), set(p.ref for p in b.outputs))
            if (ai < bi and ao <= bo) or (ai <= bi and ao < bo):
                if _place_ok(a.place, b.place) and set(a.enzymes) <= set(b.enzymes):
                    if key[a.id][0] and key[a.id][1]:
                        return [(b, a, "its molecules are all in the fuller step and it names no enzyme of its own")]
    return []


def merge_steps(pw: Pathway) -> list[dict]:
    done: list[dict] = []
    while (j := _joins(pw)):
        keep, drop, why = j[0]
        done.append({"kind": "reaction", "kept": keep.id, "joined": drop.id, "why": why})
        pw.note(keep.id, "info", f"{drop.id} was joined into this step after the database lookup: {why}.")
        _absorb(pw, keep, drop)
    seen: list = []
    for t in list(pw.transports):
        dup = next((o for o in seen if set(o.cargo) == set(t.cargo) and o.from_place == t.from_place
                    and o.to_place == t.to_place), None)
        if dup is None:
            seen.append(t)
            continue
        dup.transporters[:] = _uniq(dup.transporters + t.transporters)
        _fold_ev(dup.evidence, t.evidence)
        if t.status == "stated":
            dup.status = "stated"
        if t.scope == "core":
            dup.scope = "core"
        for g in pw.regulations:
            if g.target == t.id:
                g.target = dup.id
        _repoint_notes_checks(pw, t.id, dup.id)
        pw.note(dup.id, "info", f"{t.id} was joined into this transport after the database lookup: the same cargo and places.")
        pw.transports.remove(t)
        done.append({"kind": "transport", "kept": dup.id, "joined": t.id})
    return done


def rejoin(pw: Pathway) -> list[dict]:
    """Run the step joins; the list of what was joined is written to ``pw.run["rejoined"]``."""
    done = merge_steps(pw)
    pw.run["rejoined"] = done
    return done


def rejoin_and_mark(pw: Pathway) -> None:
    """The run's summary stage: the joins that need ids first, then build/summary.mark. A failing join is a warn note and
    the summaries still run."""
    from .summary import mark
    try:
        rejoin(pw)
    except Exception as e:  # noqa: BLE001
        pw.note("pathway", "warn", f"The joins after the lookups failed and were skipped: {type(e).__name__}: {e}")
    mark(pw)
