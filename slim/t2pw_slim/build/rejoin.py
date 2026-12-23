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
A hedged (possible) step never joins a sure one, in any rule, and C1 needs exactly one fuller step.
Before them (job 115, ERRORS.md A97) one compound join: a name that writes no D/L or open-chain form is the one compound
of the file that writes the same name with one ("1,3-bisphosphoglycerate", "3-Phospho-D-glyceroyl phosphate"), and a name
that ends in a locant and "-P" is the one that spells "phosphate". Late on purpose: joined at merge time, a database step
would disappear into the paper's hedged copy of it.
Every join is written to ``pw.run["rejoined"]`` and as a note on the kept element.
"""
from __future__ import annotations

import re

from ..lookup.compounds import _rewrite_refs, long_short
from ..lookup.kegg_cpd import MARK
from ..model import Pathway
from ..vendor.currency import is_currency
from .merge import GREEK, name_key


# C2: a place inside another one is compatible with it (only the short-copy rule C1 uses this; two steps in the two
# places are not joined by the other rules)
INSIDE = {"mitochondrial_inner_membrane": "mitochondrion", "mitochondrial_intermembrane_space": "mitochondrion",
          "chloroplast_stroma": "plastid", "chloroplast_outer_membrane": "plastid", "chloroplast_inner_membrane": "plastid",
          "chloroplast_envelope": "plastid", "plastid_envelope": "plastid", "thylakoid": "plastid",
          "er_membrane": "endoplasmic_reticulum"}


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
    for mine, theirs in ((keep.inputs, drop.inputs), (keep.outputs, drop.outputs)):
        have = {p.ref: p for p in mine}
        for p in theirs:
            if p.ref not in have:
                mine.append(p)
            elif have[p.ref].coef is None and p.coef is not None:
                have[p.ref].coef = p.coef
    keep.enzymes[:] = list(dict.fromkeys(keep.enzymes + drop.enzymes))
    keep.ec[:] = list(dict.fromkeys(keep.ec + drop.ec))
    _fold_ev(keep.evidence, drop.evidence)
    if keep.reversible is None:
        keep.reversible = drop.reversible
    if keep.place is None or (drop.place is not None and INSIDE.get(drop.place) == keep.place):  # the inner place is the more exact one
        if drop.place is not None:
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
        r.summary_of[:] = list(dict.fromkeys([keep.id if x == drop.id else x for x in r.summary_of]))
    _repoint_notes_checks(pw, drop.id, keep.id)
    pw.reactions.remove(drop)


def _joins(pw: Pathway) -> list[tuple]:
    """(keep, drop, why) for the first join the rules find, else []. A hedged (possible) step and a sure one never join:
    that would make the hedge a statement."""
    rx = pw.reactions
    key = {r.id: (_main(pw, r.inputs), _main(pw, r.outputs)) for r in rx}
    same = lambda a, b: (a.status == "possible") == (b.status == "possible")  # noqa: E731
    for i, a in enumerate(rx):
        for b in rx[i + 1:]:
            if key[a.id] == key[b.id] and a.place == b.place and same(a, b):
                return [(a, b, "the same main molecules and place")]
    for a in rx:  # C3: no place on one, and exactly one candidate
        if a.place is None:
            alike = [b for b in rx if b is not a and key[b.id] == key[a.id] and same(a, b)]
            if len(alike) == 1 and alike[0].place is not None:
                return [(alike[0], a, "the same main molecules; this copy gave no place and only one step could match")]
    for a in rx:  # C1: the short copy of exactly one fuller step
        ai, ao = {p.ref for p in a.inputs}, {p.ref for p in a.outputs}
        fuller = [b for b in rx if b is not a and same(a, b) and ai <= {p.ref for p in b.inputs}
                  and ao <= {p.ref for p in b.outputs} and (ai, ao) != ({p.ref for p in b.inputs}, {p.ref for p in b.outputs})
                  and _place_ok(a.place, b.place) and set(a.enzymes) <= set(b.enzymes)]
        if len(fuller) == 1:
            return [(fuller[0], a, "its molecules are all in the fuller step and it names no enzyme of its own")]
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


# ---------------------------------------------------------------- compounds

ANOMER = re.compile(r"\b(?:alpha|beta|aldehydo|keto)-(?=(?:dl|d|l)-)|\b(?:aldehydo|keto)-")  # never "beta-alanine"
FIXED = re.compile(r"\([rsez]\)-|\b(?:cis|trans)-")
SHORT_P = re.compile(r"(?<=\d)[\s-]*p$", re.I)  # "ribulose 5-P"


def _read(name: str) -> tuple[str, set[str]]:
    """(the key of the name without its D/L and open-chain marks and with "-P" spelled out, the D/L marks it writes)."""
    s = ANOMER.sub("", name.casefold().translate(str.maketrans(GREEK)))
    return name_key(SHORT_P.sub("phosphate", MARK.sub("", s))), set(MARK.findall(s))


def join_unmarked(pw: Pathway) -> list[dict]:
    """An unmarked name joins the ONE compound that writes it with a mark. Not when its synonyms write the other mark (cysteine
    is no D-cysteine), the other name fixes a configuration it does not ((R)-nicotine), or a step holds both (it converts them)."""
    done: list[dict] = []
    used = {p.ref for r in pw.reactions for p in r.inputs + r.outputs}
    for a in list(pw.compounds):
        own = (long_short(a.name) or (a.name,))[0]
        key, marks = _read(own)
        short = SHORT_P.search(own)
        if (marks and not short) or not key or a.id not in used or is_currency(a.name, kegg=a.kegg):
            continue
        hits = [(b, m) for b in pw.compounds if b is not a and b.id in used
                and (m := next((m for k, m in map(_read, [b.name, *b.synonyms])
                                if k == key and (m == marks if marks else m or short)), None)) is not None]
        if len(hits) != 1:
            continue
        b, want = hits[0]
        mine = set().union(*(_read(n)[1] for n in a.synonyms))
        if (mine and want and not mine & want) or set(FIXED.findall(b.name.casefold())) - set(FIXED.findall(own.casefold())) \
                or any({a.id, b.id} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions):
            continue
        b.synonyms += [s for s in dict.fromkeys([a.name, *a.synonyms]) if s != b.name and s not in b.synonyms]
        b.evidence += a.evidence
        b.suggestions = list(dict.fromkeys(b.suggestions + a.suggestions + ([a.chebi] if a.chebi and a.chebi != b.chebi else [])))
        b.side = b.side and a.side
        pw.compounds.remove(a)
        _rewrite_refs(pw, {a.id: b.id})
        pw.note(b.id, "info", f'"{a.name}" states no D/L or open-chain form and "{b.name}" is the one compound here that writes '
                              "this name with one; they were joined.")
        done.append({"kind": "compound", "kept": b.id, "joined": a.id})
    return done


def rejoin(pw: Pathway) -> list[dict]:
    """Run the step joins; the list of what was joined is written to ``pw.run["rejoined"]``."""
    pw.run["rejoined"] = done = join_unmarked(pw) + merge_steps(pw)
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
