"""Joins that need what the lookups learned (job 27): ERRORS.md C4 (the step half), C1 and C3. Runs after the database lookups, and
again before the checks (job 124) for the steps that only the places and the Rhea fill made equal.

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
A hedged (possible) step never joins a sure one, in any rule, and C1 needs exactly one fuller step.
Job 187, at the end of the run (``join_repeats``): a solid step that is another solid step once more joins it, so one reaction is not solid twice. Two charge
forms of one molecule (InChIKey without the last letter) count as one. The places must fit, the enzymes must not differ by EC, and the main
molecules are the same on each side, or one database record is on both and all of the step's molecules are in the fuller one.
Job 219 (``fold_dashed``, after it): a dashed step that is a solid step once more goes into it as evidence.
Every step join is written to ``pw.run["rejoined"]`` and as a note on the kept element. Compounds: build/rejoin_names.py.
"""
from __future__ import annotations

import re

from ..lookup.compounds import _rewrite_refs, chebi_num
from ..lookup.rhea import _fit
from ..model import Pathway
from ..vendor.currency import family, pair_group
from .merge import followed, rivals
from .rejoin_names import _one_compound, join_defined, join_side_names, join_unmarked


# C2: a place inside another one is compatible with it (only the short-copy rule C1 uses this; two steps in the two
# places are not joined by the other rules)
INSIDE = {"mitochondrial_inner_membrane": "mitochondrion", "mitochondrial_intermembrane_space": "mitochondrion",
          "chloroplast_stroma": "plastid", "chloroplast_outer_membrane": "plastid", "chloroplast_inner_membrane": "plastid",
          "chloroplast_envelope": "plastid", "plastid_envelope": "plastid", "thylakoid": "plastid",
          "er_membrane": "endoplasmic_reticulum", "golgi_membrane": "golgi", "lysosomal_lumen": "lysosome"}


def _place_ok(short, full) -> bool:
    return short in (None, full) or INSIDE.get(full) == short or INSIDE.get(short) == full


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
    other = rivals(pw, keep, drop)
    for mine, theirs in () if other else ((keep.inputs, drop.inputs), (keep.outputs, drop.outputs)):
        have = {p.ref: p for p in mine}
        for p in theirs:
            if p.ref not in have:
                mine.append(p)
            elif have[p.ref].coef is None and p.coef is not None:
                have[p.ref].coef = p.coef
    keep.enzymes[:] = list(dict.fromkeys(keep.enzymes + (followed(pw, keep, drop) if other == "cofactor" else drop.enzymes)))
    keep.ec[:] = list(dict.fromkeys(keep.ec + ([] if other == "cofactor" else drop.ec)))
    _fold_ev(keep.evidence, drop.evidence)
    if keep.reversible is None:
        keep.reversible = drop.reversible
    if keep.place is None or (drop.place is not None and (INSIDE.get(drop.place) == keep.place  # the inner place is the more exact one
                                                         or drop.place == keep.place and keep.place_inferred and not drop.place_inferred)):
        if drop.place is not None:
            keep.place, keep.place_inferred, keep.place_from = drop.place, drop.place_inferred, drop.place_from
    if keep.rhea is None and drop.rhea:
        keep.rhea, found = drop.rhea, pw.run.get("rhea_matches") or {}
        if drop.id in found:  # the Rhea checks read the match by step id
            found[keep.id] = found[drop.id]
    rank = {"stated": 0, "filled": 1, "possible": 2}
    if rank[drop.status] < rank[keep.status]:
        keep.status = drop.status
    if drop.scope == "core" or not keep.scope:
        keep.scope = drop.scope
    for g in pw.regulations:
        if g.target == drop.id:
            g.target = keep.id
    for r in pw.reactions:
        r.summary_of[:] = list(dict.fromkeys([keep.id if x == drop.id else x for x in r.summary_of]))
    _repoint_notes_checks(pw, drop.id, keep.id)
    pw.reactions.remove(drop)


def _copy(a, b) -> bool:
    """Job 124: the late pass folds only one step drawn twice: the same molecules on each side (so the kept step's chemistry does not
    change), no two Rhea records, and not a hidden summary step with a shown one."""
    same = lambda xs, ys: {p.ref for p in xs} == {p.ref for p in ys}  # noqa: E731
    return (same(a.inputs, b.inputs) and same(a.outputs, b.outputs) and bool(a.summary_of) == bool(b.summary_of)
            and (not (a.rhea and b.rhea) or a.rhea == b.rhea))


def _joins(pw: Pathway, late: bool = False) -> list[tuple]:
    """(keep, drop, why) for the first join the rules find, else []. A hedged (possible) step and a sure one never join:
    that would make the hedge a statement."""
    rx = pw.reactions
    key = {r.id: (_main(pw, r.inputs), _main(pw, r.outputs)) for r in rx}
    nad = {r.id: {g for p in r.inputs + r.outputs if (c := pw.compound(p.ref))
                  and (g := pair_group(family(c.name, kegg=c.kegg))) in ("nad", "nadp")} for r in rx}
    same = lambda a, b: (a.status == "possible") == (b.status == "possible")  # noqa: E731
    apart = lambda a, b: late and not _copy(a, b) or nad[a.id] and nad[b.id] and nad[a.id] != nad[b.id]  # noqa: E731. Only ever blocks
    for i, a in enumerate(rx):
        for b in rx[i + 1:]:
            if key[a.id] == key[b.id] and a.place == b.place and same(a, b) and not apart(a, b):
                return [(a, b, "the same main molecules and place")]
    for a in rx:  # C3: no place on one, and exactly one candidate
        if a.place is None:
            alike = [b for b in rx if b is not a and key[b.id] == key[a.id] and same(a, b)]
            if len(alike) == 1 and alike[0].place is not None and not apart(alike[0], a):
                return [(alike[0], a, "the same main molecules; this copy gave no place and only one step could match")]
    for a in rx:  # C1: the short copy of exactly one fuller step
        ai, ao = {p.ref for p in a.inputs}, {p.ref for p in a.outputs}
        fuller = [b for b in rx if b is not a and same(a, b) and ai <= {p.ref for p in b.inputs}
                  and ao <= {p.ref for p in b.outputs} and (ai, ao) != ({p.ref for p in b.inputs}, {p.ref for p in b.outputs})
                  and _place_ok(a.place, b.place) and set(a.enzymes) <= set(b.enzymes)]
        if len(fuller) == 1 and not apart(fuller[0], a):
            return [(fuller[0], a, "its molecules are all in the fuller step and it names no enzyme of its own")]
    return []


def _ecs(pw: Pathway, r) -> set[str]:
    return {*r.ec, *(e for i in r.enzymes if (p := pw.protein(i)) for e in p.ec)}


def other_enzyme(pw: Pathway, r, x) -> bool:
    """Both steps have EC numbers, their own or their enzymes', and share none."""
    a, b = _ecs(pw, r), _ecs(pw, x)
    return bool(a and b and not a & b)


def _mol(pw: Pathway, ref: str) -> str:
    """The molecule behind a participant: acid and base forms share the InChIKey up to its last letter."""
    k = (c.inchikey or "") if (c := pw.compound(ref)) is not None else ""
    return k[:25] if len(k) == 27 else ref


def _forms(pw: Pathway, keep, drop) -> set[tuple[str, str]]:
    """(``drop``'s compound, ``keep``'s) for each molecule the two steps write as two compounds."""
    mine = {_mol(pw, p.ref): p.ref for p in keep.inputs + keep.outputs}
    return {(p.ref, mine[m]) for p in drop.inputs + drop.outputs if (m := _mol(pw, p.ref)) in mine and mine[m] != p.ref}


def _two(pw: Pathway, x: str, y: str) -> bool:
    """Two KEGG ids are two molecules, whatever the InChIKeys say (cellulose and callose share one)."""
    a, b = pw.compound(x), pw.compound(y)
    return bool(a.kegg and b.kegg and a.kegg != b.kegg)


def _both_sides(pw: Pathway, r) -> bool:
    """A step with a molecule on both sides is no reading of one reaction, so nothing joins it or is joined to it."""
    return any((c := pw.compound(i)) is None or family(c.name, kegg=c.kegg) not in ("h2o", "h+")
               for i in {p.ref for p in r.inputs} & {p.ref for p in r.outputs})


def _records(r, db: str) -> set[str]:
    return {e.accession for e in r.evidence if e.kind == "db" and e.db == db} | ({r.rhea} if db == "Rhea" and r.rhea else set())


def _again(pw: Pathway, a, b, like: dict | None = None) -> str:
    """Why solid step ``a`` is step ``b`` once more, else "". Never two steps with different records of one database, different places, NAD against NADP,
    a foreign enzyme EC, two KEGG molecules, or a molecule on both sides. ``like`` (job 290): ``b``'s molecules read as ``a``'s; then KEGG records may differ."""
    pair = lambda r: {g for p in r.inputs + r.outputs if (c := pw.compound(p.ref))  # noqa: E731
                      and (g := pair_group(family(c.name, kegg=c.kegg))) in ("nad", "nadp")}
    canon = lambda i: (like or {}).get(i, i)  # noqa: E731
    # two forms read as one molecule are main in both when either is (job 446: cyanide is a side molecule, hydrogen cyanide is not)
    mains = {canon(p.ref) for r in (a, b) for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) is not None and not c.side}
    def sides(r, main: bool) -> list[frozenset]:  # a side of side molecules alone is read whole, but water and H+ tell no two reactions apart
        out = []
        for parts in (r.inputs, r.outputs):
            every = [p.ref for p in parts]
            own = [i for i in every if (c := pw.compound(i)) is not None and (not c.side or like and canon(i) in mains)]
            if not (main and own):
                own = [i for i in every if not ((c := pw.compound(i)) and family(c.name, kegg=c.kegg) in ("h2o", "h+"))]
            out.append(frozenset(_mol(pw, (like or {}).get(i, i)) for i in own))
        return out

    main = sides(a, True)
    same = all(main) and main == sides(b, True)
    records = {db: (_records(a, db), _records(b, db)) for db in ("KEGG", "Rhea")}
    foreign = lambda x, y: bool(_ecs(pw, y)) and any((p := pw.protein(i)) and p.ec and not set(p.ec) & _ecs(pw, y) for i in x.enzymes)  # noqa: E731
    if (any(x and y and not x & y and not (same and like is not None and db == "KEGG") for db, (x, y) in records.items()) or pair(a) and pair(b) and pair(a) != pair(b)
            or not (_place_ok(a.place, b.place) or _place_ok(b.place, a.place)) or other_enzyme(pw, a, b) or foreign(a, b) or foreign(b, a)
            or _both_sides(pw, a) or _both_sides(pw, b) or any(_two(pw, x, y) for x, y in _forms(pw, a, b))):
        return ""
    if same:
        return SAME
    if (any(x & y for x, y in records.values()) and all(len(y) < 2 for _, y in records.values())  # a step of two records is a lumped one
            and all(x and x <= y for x, y in zip(sides(a, False), sides(b, False)))):
        return "one database record, and its molecules are all in the fuller step"
    return ""


def _one_rhea(pw: Pathway, a, b):
    """Job 290: when two steps of one Rhea id are one step with one ChEBI id or family read as one molecule, the step whose equation stays (never a
    mix): best fit to the cached record, then fuller. None also for two stereo forms under the id, an unshown short step or a left-over in use."""
    ids, refs = _records(a, "Rhea"), lambda r: {p.ref for p in r.inputs + r.outputs}
    fam = pw.run.get("chebi_families") or {}
    num = lambda i: chebi_num((c := pw.compound(i)) and c.chebi)  # noqa: E731
    like = lambda i, j: (m := num(i)) and (n := num(j)) and (m == n or n in fam.get(m, []) or m in fam.get(n, []))  # noqa: E731
    why = len(ids) == 1 and ids == _records(b, "Rhea") and _again(pw, a, b, {i: j for i in refs(b) - refs(a) for j in refs(a) - refs(b) if like(i, j)})
    rec = next(((m["in_side"], m["out_side"]) for m in (pw.run.get("rhea_matches") or {}).values() if m["rhea_id"] in ids), None)
    exact = {k for r in pw.reactions if ids & _records(r, "Rhea") for i in refs(r)
             if (k := ((c := pw.compound(i)) and c.inchikey or "")[:25]) and "UHFFFAOYSA" not in k}
    if not why or why != SAME and not rec or len(exact) > len({k[:14] for k in exact}) or None in map(pw.compound, refs(a) | refs(b)):
        return None
    fit = lambda r: max((_fit(pw, r, *way, fam) or {}).get("score", -99) for way in (rec, rec[::-1])) if rec else 0  # noqa: E731. Either way round
    used = {i for r in pw.reactions if r not in (a, b) and r.status != "possible" and not r.summary_of for i in refs(r)}.union(*(t.cargo for t in pw.transports if t.status != "possible"))
    return next((x for x, y in sorted(((a, b), (b, a)), key=lambda xy: -len(refs(xy[0]))) if fit(x) == max(fit(a), fit(b)) and (why == SAME or fit(x) > fit(y) and len(refs(x)) > len(refs(y)))
                 and not _main(pw, y.inputs + y.outputs) & (used - refs(x))), None)


def join_repeats(pw: Pathway) -> None:
    """Job 187: join every solid step that repeats another, after the last rule that dashes or raises a step: the scope rules count how many
    solid steps use a compound, so joining earlier changed what else stayed solid. A step with no place that could be a step of two places
    joins neither."""
    done: list[dict] = []
    while True:
        solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
        hits = {r.id: [(x, why) for x in solid if x is not r and (why := _again(pw, r, x) or _one_rhea(pw, r, x) and RHEA)] for r in solid}
        torn = {r.id for r in solid if r.place is None and len({x.place for x, _ in hits[r.id]}) > 1}
        for drop in reversed(solid):  # the later copy joins the earlier one
            found = [(x, why) for x, why in hits[drop.id] if x.id not in torn]
            if drop.id in torn or not found:
                continue
            keep, why = found[0]
            forms = set() if why == RHEA else _forms(pw, keep, drop)  # job 290: only the steps join, never the two forms
            if any({a, b} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions for a, b in forms):
                continue  # a step converts one form into the other, so they stay two
            break
        else:
            pw.run["rejoined"] = pw.run.get("rejoined", []) + done + fold_dashed(pw)
            return
        for a, b in forms:
            _one_compound(pw, pw.compound(a), pw.compound(b))
        done.append({"kind": "reaction", "kept": keep.id, "joined": drop.id, "why": why})
        pw.note(keep.id, "info", f"{drop.id} was joined into this step, one reaction is one step: {why}.")
        said = (keep.place, False, keep.place_from) if keep.place and not keep.place_inferred and drop.place_inferred and (drop.place_from or "the steps").startswith("the ") else None
        if why == RHEA:  # one equation stays whole, so _absorb adds no molecule
            eq = _one_rhea(pw, drop, keep)  # the order the hit was found in: the short-step rule has a direction
            keep.inputs[:], keep.outputs[:], drop.inputs[:], drop.outputs[:] = list(eq.inputs), list(eq.outputs), [], []
        _absorb(pw, keep, drop)
        if said:  # a neighbour guess, even an inner one, never overrides a stated place; a database's inner place does, as in _absorb
            keep.place, keep.place_inferred, keep.place_from = said


SAME = "the same main molecules on each side"
RHEA = "one Rhea record on both, run the same way"
NOTE_EC = re.compile(r"\b\d+\.\d+\.\d+\.(?:n?\d+|-)")  # the EC numbers a record's note gives


def _within(pw: Pathway, drop, keep) -> bool:
    """Every molecule of ``drop`` but water and H+ is in ``keep``, side by side: another donor or co-substrate is another step."""
    said = lambda ps: {_mol(pw, p.ref) for p in ps  # noqa: E731
                       if not ((c := pw.compound(p.ref)) and family(c.name, kegg=c.kegg) in ("h2o", "h+"))}
    return said(drop.inputs) <= said(keep.inputs) and said(drop.outputs) <= said(keep.outputs)


def _tied(pw: Pathway, drop, keep) -> bool:
    """``drop`` names no enzyme of its own, or an EC number or a database record ties the two."""
    return (set(drop.enzymes) <= set(keep.enzymes) or bool(_ecs(pw, drop) & _ecs(pw, keep))
            or any(_records(drop, db) & _records(keep, db) for db in ("KEGG", "Rhea")))


def fold_dashed(pw: Pathway) -> list[dict]:
    """Job 219: a dashed step that is a solid step once more, the same way round, goes into it as evidence. The solid step's chemistry,
    place, status, enzymes and EC numbers stay as they are: a dashed step's enzyme is often one the organism has no gene for. Its notes
    (under its id) and regulations move. Its checks judged its own fields and equation, so they go to ``rejoined`` only, and so does a
    database record whose EC numbers are all another enzyme's than the solid step's: it is another reaction. So
    does a paper's quote when the solid step has none. A step with no place that
    fits solid steps of two places stays."""
    solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
    # all pairs first: folded evidence never ties the next pair
    hits = [(d, [s for s in solid if _again(pw, d, s) == SAME and not _forms(pw, s, d) and _within(pw, d, s) and _tied(pw, d, s)])
            for d in pw.reactions if d.status == "possible" and not d.summary_of]
    done: list[dict] = []
    for drop, found in hits:
        if not found or drop.place is None and len({s.place for s in found}) > 1:
            continue
        keep = found[0]
        names = [p.name for i in drop.enzymes if (p := pw.protein(i))]
        for n in pw.notes:
            if n.about == drop.id:
                n.text = f"Of the folded dashed step {drop.id}: {n.text}"
        pw.note(keep.id, "info", f"The dashed step {drop.id} was folded into this step, the same main molecules the same way round. "
                                 f"Its enzyme ({', '.join(names) or 'none named'}; EC {', '.join(drop.ec) or 'none'}; "
                                 f"place {drop.place or 'none'}) is not added to this step.")
        own = _ecs(pw, keep)
        other = [e for e in drop.evidence if e.kind == "db" and own and (said := set(NOTE_EC.findall(e.note or ""))) and not said & own]
        # a dashed step's quote does not make a database step one that the paper states
        quotes = [e for e in drop.evidence if e.kind == "paper"] if not any(e.kind == "paper" for e in keep.evidence) else []
        done.append({"kind": "reaction", "kept": keep.id, "joined": drop.id, "why": "a dashed copy of a solid step",
                     "enzymes": names, "ec": drop.ec, "other_records": [f"{e.db} {e.accession}" for e in other], "quotes": [f"{e.paper}: {e.quote}" for e in quotes],
                     "checks": [f"{c.name} {c.verdict}: {c.detail}" for c in pw.checks if c.about == drop.id]})
        _fold_ev(keep.evidence, [e for e in drop.evidence if e not in other + quotes])
        for g in pw.regulations:
            if g.target == drop.id:
                g.target = keep.id
        for r in pw.reactions:
            if drop.id in r.summary_of:
                r.summary_of[:] = list(dict.fromkeys(keep.id if x == drop.id else x for x in r.summary_of))
        (pw.run.get("rhea_matches") or {}).pop(drop.id, None)
        pw.checks[:] = [c for c in pw.checks if c.about != drop.id]
        _repoint_notes_checks(pw, drop.id, keep.id)
        pw.reactions.remove(drop)
    return done


def merge_steps(pw: Pathway, late: bool = False) -> list[dict]:
    done: list[dict] = []
    while (j := _joins(pw, late)):
        keep, drop, why = j[0]
        done.append({"kind": "reaction", "kept": keep.id, "joined": drop.id, "why": why})
        pw.note(keep.id, "info", f"{drop.id} was joined into this step after the database lookup: {why}.")
        _absorb(pw, keep, drop)
    if late:  # reactions only: the transport rule below has no guard for a hedged copy
        return done
    seen: list = []
    for t in list(pw.transports):
        dup = next((o for o in seen if set(o.cargo) == set(t.cargo) and o.from_place == t.from_place
                    and o.to_place == t.to_place), None)
        if dup is None:
            seen.append(t)
            continue
        dup.transporters[:] = list(dict.fromkeys(dup.transporters + t.transporters))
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
    join_defined(pw)
    join_unmarked(pw)
    pw.run["rejoined"] = done = merge_steps(pw)
    return done


def rejoin_late(pw: Pathway) -> None:
    """Job 124: the run's last join, after the stages that give places and Rhea records. Job 130: the second names come from those
    stages and from the joins themselves, so they are joined after it."""
    pw.run["rejoined"] = pw.run.get("rejoined", []) + merge_steps(pw, late=True)
    join_side_names(pw)


def rejoin_and_mark(pw: Pathway) -> None:
    """The run's summary stage: the joins that need ids first, then build/summary.mark. A failing join is a warn note and
    the summaries still run."""
    from .summary import mark
    try:
        rejoin(pw)
    except Exception as e:  # noqa: BLE001
        pw.note("pathway", "warn", f"The joins after the lookups failed and were skipped: {type(e).__name__}: {e}")
    mark(pw)
