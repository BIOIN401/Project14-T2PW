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
Every step join is written to ``pw.run["rejoined"]`` and as a note on the kept element. Compounds: ``join_unmarked``.
"""
from __future__ import annotations

import re

from ..lookup.abbrev import COMMON, expand
from ..lookup.compounds import _rewrite_refs, long_short
from ..lookup.kegg_cpd import MARK
from ..model import Pathway
from ..vendor.currency import family, pair_group
from .merge import GREEK, followed, name_key, rivals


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


def _again(pw: Pathway, a, b) -> str:
    """Why solid step ``a`` is step ``b`` once more, else "". Never two steps with different records of one database, different places,
    NAD against NADP, an enzyme whose EC numbers the other step's do not include, two KEGG molecules, or a molecule on both sides."""
    pair = lambda r: {g for p in r.inputs + r.outputs if (c := pw.compound(p.ref))  # noqa: E731
                      and (g := pair_group(family(c.name, kegg=c.kegg))) in ("nad", "nadp")}
    records = {db: (_records(a, db), _records(b, db)) for db in ("KEGG", "Rhea")}
    foreign = lambda x, y: bool(_ecs(pw, y)) and any((p := pw.protein(i)) and p.ec and not set(p.ec) & _ecs(pw, y) for i in x.enzymes)  # noqa: E731
    if (any(x and y and not x & y for x, y in records.values()) or pair(a) and pair(b) and pair(a) != pair(b)
            or not (_place_ok(a.place, b.place) or _place_ok(b.place, a.place)) or other_enzyme(pw, a, b) or foreign(a, b) or foreign(b, a)
            or _both_sides(pw, a) or _both_sides(pw, b) or any(_two(pw, x, y) for x, y in _forms(pw, a, b))):
        return ""

    def sides(r, main: bool) -> list[frozenset]:  # a side of side molecules alone is read whole, but water and H+ tell no two reactions apart
        out = []
        for parts in (r.inputs, r.outputs):
            every = [p.ref for p in parts]
            own = [i for i in every if (c := pw.compound(i)) is not None and not c.side]
            if not (main and own):
                own = [i for i in every if not ((c := pw.compound(i)) and family(c.name, kegg=c.kegg) in ("h2o", "h+"))]
            out.append(frozenset(_mol(pw, i) for i in own))
        return out

    main = sides(a, True)
    if all(main) and main == sides(b, True):
        return "the same main molecules on each side"
    if (any(x & y for x, y in records.values()) and all(len(y) < 2 for _, y in records.values())  # a step of two records is a lumped one
            and all(x and x <= y for x, y in zip(sides(a, False), sides(b, False)))):
        return "one database record, and its molecules are all in the fuller step"
    return ""


def join_repeats(pw: Pathway) -> None:
    """Job 187: join every solid step that repeats another, after the last rule that dashes or raises a step: the scope rules count how many
    solid steps use a compound, so joining earlier changed what else stayed solid. A step with no place that could be a step of two places
    joins neither."""
    done: list[dict] = []
    while True:
        solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
        hits = {r.id: [(x, why) for x in solid if x is not r and (why := _again(pw, r, x))] for r in solid}
        torn = {r.id for r in solid if r.place is None and len({x.place for x, _ in hits[r.id]}) > 1}
        for drop in reversed(solid):  # the later copy joins the earlier one
            found = [(x, why) for x, why in hits[drop.id] if x.id not in torn]
            if drop.id in torn or not found:
                continue
            keep, why = found[0]
            forms = _forms(pw, keep, drop)
            if any({a, b} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions for a, b in forms):
                continue  # a step converts one form into the other, so they stay two
            break
        else:
            pw.run["rejoined"] = pw.run.get("rejoined", []) + done
            return
        for a, b in forms:
            _one_compound(pw, pw.compound(a), pw.compound(b))
        done.append({"kind": "reaction", "kept": keep.id, "joined": drop.id, "why": why})
        pw.note(keep.id, "info", f"{drop.id} was joined into this step, one reaction is one step: {why}.")
        said = (keep.place, False, keep.place_from) if keep.place and not keep.place_inferred and drop.place_inferred and (drop.place_from or "the steps").startswith("the ") else None
        _absorb(pw, keep, drop)
        if said:  # a neighbour guess, even an inner one, never overrides a stated place; a database's inner place does, as in _absorb
            keep.place, keep.place_inferred, keep.place_from = said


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


ANOMER = re.compile(r"\b(?:alpha|beta)-(?=(?:dl|d|l)-)")  # never "beta-alanine"
MARKS = (re.compile(r"(?<![a-z0-9])(d|l)-(?=\w)"), re.compile(r"\b(alpha|beta)-(?=[dl]-)"), re.compile(r"\(([rs])\)-"))
SHORT_P = re.compile(r"(?<=\d)[\s-]*p$", re.I)  # "ribulose 5-P"


def _read(name: str) -> tuple[str, set[str]]:  # (key without D/L marks, "-P" spelled out; the marks)
    s = ANOMER.sub("", name.casefold().translate(str.maketrans(GREEK)))
    return name_key(SHORT_P.sub("phosphate", MARK.sub("", s))), set(MARK.findall(s))


def _clash(a, b) -> bool:
    """Both write a D/L, anomer or (R)/(S) mark and share none. The other name decides, its synonyms where it is silent,
    but never on the anomer (databases list every anomer there). ChEBI's names carry HTML tags."""
    said = lambda names, mark: {m for n in names for m in  # noqa: E731
                                mark.findall(re.sub(r"<[^>]+>", "", n).casefold().translate(str.maketrans(GREEK)))}
    return any((x := said([a.name, *a.synonyms], m)) and (y := said([b.name], m) or m is not MARKS[1] and said(b.synonyms, m))
               and not x & y for m in MARKS)


def _one_compound(pw: Pathway, a, b) -> None:
    """``a`` joins ``b``: names, evidence, suggestions and every reference move."""
    b.synonyms = [s for s in dict.fromkeys([*b.synonyms, a.name, *a.synonyms]) if s != b.name]
    b.evidence += a.evidence
    b.suggestions = list(dict.fromkeys(b.suggestions + a.suggestions + ([a.chebi] if a.chebi and a.chebi != b.chebi else [])))
    b.side = b.side or a.side
    pw.compounds.remove(a)
    _rewrite_refs(pw, {a.id: b.id})
    pw.note(b.id, "info", f'"{a.name}" was joined to "{b.name}": one compound under two names.')


def join_side_names(pw: Pathway) -> None:
    """Job 130: one side of a step names one side molecule twice ("ferrous iron" and "Fe2+", "free ammonia" and "ammonia"): one
    compound, the one whose database id is that molecule's. "nad(p)" covers two molecules, so it never joins."""
    for r in pw.reactions:
        for side in (r.inputs, r.outputs):
            seen: dict[str, str] = {}
            for p in list(side):
                c = pw.compound(p.ref)
                f = c and family(re.sub(r"^free[\s-]+", "", c.name, flags=re.I))
                if not f or f == "nad(p)":
                    continue
                first = pw.compound(seen.setdefault(f, c.id))
                if first.id != c.id:
                    a, b = sorted((first, c), key=lambda x: family(None, x.chebi, x.kegg) == f)
                    for ps in (ps for x in pw.reactions for ps in (x.inputs, x.outputs)):
                        both = [q for q in ps if q.ref in (a.id, b.id)]
                        if len(both) == 2:  # a second name is not a second molecule: one participant, the larger given number
                            both[0].coef = max(both[0].coef or 0, both[1].coef or 0) or None
                            ps.remove(both[1])
                    _one_compound(pw, a, b)
                    seen[f] = b.id


def join_unmarked(pw: Pathway) -> None:
    """A97: an unmarked name joins the ONE compound that writes it with a mark, unless they clash, the other fixes an
    (R)/(S) it does not, or a step converts them. Late: earlier, a database step vanishes into the paper's hedged copy."""
    for a in list(pw.compounds):
        own = (long_short(a.name) or (a.name,))[0]
        key, marks = _read(own)
        short = SHORT_P.search(own)
        if (marks and not short) or not key:
            continue
        hits = [b for b in pw.compounds if b is not a
                and any(k == key and (m == marks if marks else m or short) for k, m in map(_read, [b.name, *b.synonyms]))]
        if len(hits) != 1 or _clash(a, b := hits[0]) or set(MARKS[2].findall(b.name.casefold())) - set(MARKS[2].findall(own.casefold())) \
                or any({a.id, b.id} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions):
            continue
        _one_compound(pw, a, b)


def join_defined(pw: Pathway) -> None:
    """A146: a short compound name whose long form (the paper's own, or abbrev.COMMON) is another compound's NAME is that
    compound ("MCFAs" and "medium-chain fatty acid"; a class entry or a missing id kept them apart). Not when their ChEBI
    KEGG, HMDB, PubChem, PathBank or InChIKey ids differ, a step holds both, or two compounds carry the long name. A synonym is not enough."""
    plain = lambda n: name_key(n).removesuffix("s")  # noqa: E731
    for a in list(pw.compounds):
        long = expand(a.name, pw.run.get("short_names") or {}) or COMMON.get(a.name)
        hits = [b for b in pw.compounds if b is not a and long and plain(b.name) == plain(long)]
        if len(hits) != 1 or any({a.id, hits[0].id} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions):
            continue
        b, ids = hits[0], ("chebi", "kegg", "hmdb", "pubchem", "pathbank", "inchikey")
        if any(getattr(a, k) and getattr(b, k) and getattr(a, k) != getattr(b, k) for k in ids):
            continue
        for k in (*ids, "cas", "drugbank", "formula", "charge", "smiles"):
            setattr(b, k, getattr(a, k) if getattr(b, k) is None else getattr(b, k))
        _one_compound(pw, a, b)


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
