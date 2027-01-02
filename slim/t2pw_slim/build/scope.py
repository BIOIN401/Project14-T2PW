"""Scope (job 88): every reaction records why it belongs to the named pathway, and one that does not stays `possible`.

Only the working file is read. Nothing is judged without a compound that is the subject of the pathway's name. A step belongs
when it has the subject, cites a database record of this pathway, is a paper step not marked as another pathway's, or a chain
of main compounds (no side, currency or hub compound) links it to one of those. A step with no such reason is dashed only when
every main compound has a KEGG id; without ids two names for one compound look like no link. Judged over the whole pathway
each time: a step it dashed (``scoped`` keeps the status it had) comes back once a later step links it. It never raises any
other possible step. A transport gets a reason and is never dashed.

Job 92: a step of the search loop (``run["links"]``) whose id its go tool listed, or (job 98) a step of UniProt's pathway lines,
with no paper quote and no record but Rhea's (which has no pathway), is held to more, ids or not: it must share a main compound, by element or KEGG id, with a solid step that belongs (the step the model named is tried first), or
be a first step of an empty file. When the file has nothing to join, or the step has no main compound, the rule above judges.
Every other step is judged as above. The model's reason is shown for every step of the loop.

Job 116: a step the model called a neighbour, with no record but the paper's or Rhea's, is not tied by a shared compound unless
it supplies one: a main product of it (a hub counts here) is used by a step that belongs and is not itself called a
neighbour. A database step tied only through a step dashed this way falls with it.

Job 120: a part marked neighbour of such a step (its ``summary_of``) is judged as that step. A shared compound ties it only
when the part or the step supplies one; with no reason it is dashed, ids or not. A part with a reason of its own keeps it.

Job 121: a reaction with the same compounds in and out changes nothing: it is `possible` and ties no other step.
Job 164: so is one that keeps a molecule on both sides and does not turn another into another (``unchanged``).

Job 126: dash_unconfirmed() is a separate rule, run after this one: a solid step no database confirms is `possible`.
Job 168: a record held because the organism has no gene for it confirms nothing.

Job 148 (product owner, 2026-12-24): join_neighbours() runs once, after both. A dashed step of a neighbouring KEGG map, with a gene
of the organism, is solid when it makes or uses a main compound of a step that has the subject or this pathway's own record. One
round: a raised step ties no other, and the search loop never sees one. Not raised: against KEGG's arrow or with no arrow to read,
a compound or a protein's residue on both sides, or a copy of a solid step.

Job 177: in the same call, a step `connect` added to join two compounds (lookup/kegg_link.py) is solid when both compounds are
main compounds of solid steps and KEGG's arrow agrees with the way it is written. The same three faults keep it dashed.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

from ..checks.off_route import _goal, main_compounds
from ..lookup.http import FetchError
from ..lookup.kegg_link import JOIN
from ..lookup.kegg_parse import BATCH, _get
from ..lookup.kegg_solid import MAP, own_map, unresolved
from ..lookup.quote_org import step_missed
from ..lookup.uniprot_path import NOTE as LINE
from ..model import Pathway, Reaction
from ..vendor.currency import family, is_currency
from .orient import MAPNOTE, _cites, _verdict, module_lines, parse_kgml


LOOP = "the search loop"  # in the note of every source the loop added
GO = "the search loop (go list)"  # and of a source whose id the loop's go tool listed (llm/agent.py)
RESIDUE = re.compile(r"(?i)^(protein|enzyme)\b")  # an amino acid of an enzyme on both sides: half a reaction


def _curated(pw: Pathway, r: Reaction, asked: bool) -> str:
    """The database record of this pathway that the step already cites. ``asked``: the link rule covers the step, so the loop's
    own tool lines are no record; one a later stage added is."""
    for e in r.evidence:
        note = e.note or ""
        if asked and LOOP in note:
            continue
        if (e.db in ("Reactome", "Plant Reactome", "PlantCyc", "AraCyc") and " pathway " in note) or (
                e.db == "KEGG" and ("KEGG module M" in note or ((m := MAP.search(note)) and own_map(pw, m[1])))):
            return f"the {e.db} record of this pathway lists it ({e.accession})"
    return ""


def _listed_only(r: Reaction) -> bool:
    """A list of one gene set's reactions, the loop's go list or UniProt's pathway lines, is all that backs the step."""
    listed = lambda e: GO in (e.note or "") or LINE in (e.note or "")  # noqa: E731
    return any(map(listed, r.evidence)) and not any(
        e.kind == "paper" or (e.kind == "db" and e.db != "Rhea" and not listed(e)) for e in r.evidence)


def _said(pw: Pathway) -> dict[str, list[dict]]:
    """{step id: the model's joins} for the steps of the search loop."""
    loop = {r.id for r in pw.reactions if any(LOOP in (e.note or "") for e in r.evidence)}  # an id can be used again
    return {i: ls for i, ls in (pw.run.get("links") or {}).items() if i in loop}


def _borrowed(r: Reaction) -> bool:
    """The model called it a neighbour, and no record with a pathway says otherwise (off_route's test, job 94)."""
    return r.scope == "neighbour" and all(e.kind == "paper" or e.db == "Rhea" for e in r.evidence)


def _shared(pw: Pathway, a: set[str], b: set[str]):
    """The main compound both steps hold, by element or by KEGG id."""
    ids = {pw.compound(c).kegg for c in a} - {None, ""}
    return next((x for x in map(pw.compound, sorted(b)) if x.id in a or x.kegg in ids), None)


NOGENE = re.compile(r" has no gene for (?:it|EC)\b")  # as lookup/kegg.py, kegg_split.py and llm/agent_ground.py write it
FULLEC = re.compile(r"\b\d+\.\d+\.\d+\.n?\d+")
NAMED = "has a gene of the organism, so it is only possible"  # lookup/reactome.py: none of the enzymes the record names
GENERIC = re.compile(r"\)n|R(?![a-z])")  # a formula with a repeat unit or an R group: a polymer or a carrier


def unchanged(pw: Pathway, r: Reaction) -> bool:
    """Job 121 and 164: the step changes nothing. Its sides hold the same compounds, or a molecule stands on both and no other
    molecule turns into another. A molecule here has an id and is no side, currency, class, polymer or R-group compound, so a
    carrier, a growing chain or a catalyst beside a real conversion does not count. The one on both sides must have a formula (ChEBI
    gives a polymer such as starch none). ATP + water -> ADP + phosphate with a molecule
    on both sides is a pump written as a reaction: it is a transport and stays."""
    first: dict = {}
    same = {c.id: first.setdefault(c.kegg or c.id, c.id) for c in pw.compounds}  # job 445: two ids with one KEGG id are one molecule
    ins, outs = ({same.get(p.ref, p.ref) for p in side} for side in (r.inputs, r.outputs))
    mols = {c.id for c in map(pw.compound, ins | outs) if c and (c.kegg or c.chebi or c.pubchem or c.inchikey)
            and not (c.side or c.is_class or is_currency(c.name, kegg=c.kegg) or GENERIC.search(c.formula or ""))}
    fams = lambda ids: {family(c.name, c.chebi, c.kegg) for c in map(pw.compound, ids) if c}  # noqa: E731
    if {"atp", "h2o"} <= fams(ins - outs) and {"adp", "pi"} <= fams(outs - ins):
        return False
    return ins == outs or any(pw.compound(i).formula for i in ins & outs & mols) and not ((ins - outs) & mols and (outs - ins) & mols)


def restore(pw: Pathway) -> None:
    """Take back everything mark() wrote."""
    for r in pw.reactions:
        if r.scoped and r.status == "possible":
            r.status = r.scoped
        r.scoped = r.why = ""
    for t in pw.transports:
        t.why = ""
    pw.notes = [n for n in pw.notes if not n.text.startswith("Scope: ")]


def mark(pw: Pathway) -> list[str]:
    """Set every step's ``why`` and dash the solid reactions with no reason. Returns their ids."""
    restore(pw)
    for r in pw.reactions:  # job 121: out/sbml.py never shows a step with the same compounds in and out
        if r.status != "possible" and r.inputs and unchanged(pw, r):
            r.scoped, r.status = r.status, "possible"
            pw.note(r.id, "info", "Scope: a molecule stands on both sides and no other molecule turns into another, so the step is possible and not in the SBML.")
    goal, said = _goal(pw), _said(pw)
    claims = {r.id: said.get(r.id, []) for r in pw.reactions  # the steps the link rule covers
              if _listed_only(r) and (r.id in said or any(LINE in (e.note or "") for e in r.evidence))}
    if not goal and not said and not claims:
        for s in pw.reactions + pw.transports:
            s.why = "not judged: no compound of the pathway is its subject"
        return []
    link = {c: "the subject" for c in goal}  # compound -> what ties it here
    summed = {i for r in pw.reactions for i in r.summary_of}
    whole = {i: s for s in sorted(pw.reactions, key=_borrowed, reverse=True) for i in s.summary_of}  # one not borrowed wins
    judged = lambda r: s if r.scope == "neighbour" and (s := whole.get(r.id)) and _borrowed(s) else r  # noqa: E731  job 120
    solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
    uses: dict[str, int] = {}
    for p in (p for r in solid for p in r.inputs + r.outputs):
        uses[p.ref] = uses.get(p.ref, 0) + 1
    mains = {r.id: main_compounds(pw, r, goal, uses) for r in pw.reactions}
    for r in pw.reactions:
        stated = r.scope != "neighbour" and any(e.kind == "paper" for e in r.evidence)
        r.why = (f"it has {pw.compound(min(mains[r.id] & goal)).name}, the pathway's subject" if mains[r.id] & goal else
                 _curated(pw, r, r.id in claims) or ("a paper states it; not marked as another pathway" if stated else ""))
    for r in solid:
        for c in mains[r.id] if r.why else ():
            link.setdefault(c, f"step {r.id}")
    steps = {r.id: r for r in solid}

    def dashable(r: Reaction) -> bool:
        return bool(goal and mains[r.id]) and not unresolved(pw, r.inputs + r.outputs)

    def ties(t: Reaction) -> bool:
        """It belongs, or this rule never dashes it."""
        return bool(t.why) or (t.id not in claims and not dashable(t))

    def joined(r: Reaction) -> str:
        """The step the model named when it holds, else any solid step that belongs: ids decide, not how the model wrote it."""
        if any(x.get("first") for x in claims[r.id]):
            return "it is a first step and joins the subject"
        named = {x["to"] for x in claims[r.id]}
        for t in sorted(solid, key=lambda t: t.id not in named):
            if t is not r and ties(t) and (c := _shared(pw, mains[r.id], mains[t.id])):
                return f"it joins step {t.id} through {c.name}" + ("" if t.id in named else " (found by code, not named by the model)")
        return ""
    if not any(map(ties, solid)) and not any(x.get("first") for i, ls in claims.items() if i in steps for x in ls):
        claims = {}  # nothing in the file to hang on: judged as in job 88, so this rule never empties a pathway
    def supplies(r: Reaction) -> bool:
        out = main_compounds(pw, r, goal, {}) & {p.ref for p in r.outputs}  # no hub limit: it stops chains, not a supplier
        return any(t.why and t.scope != "neighbour" and out & {p.ref for p in t.inputs} for t in solid)
    found = True
    while found:  # walk out from what belongs, through solid steps only
        found = False
        for r in pw.reactions:
            if r.why:
                continue
            if r.id in claims:
                r.why = joined(r)
            elif (shared := sorted(mains[r.id] & set(link))) and (not _borrowed(judged(r)) or supplies(r) or supplies(judged(r))):
                r.why = f"it shares {pw.compound(shared[0]).name} with {link[shared[0]]}"
            if r.why:
                if r.id in steps:
                    found = True
                    for c in mains[r.id]:
                        link.setdefault(c, f"step {r.id}")
    off = {r.id for r in pw.reactions if (s := judged(r)) is not r and not s.why}  # the parts of a step with no reason to be here
    summed -= off
    dashed = []
    for r in (r for r in pw.reactions if not r.why):
        if r.id in claims and mains[r.id]:
            r.why = "no link: no step that belongs shares a main compound with it, by element or KEGG id"
        elif not goal:
            r.why = "not judged: no compound of the pathway is its subject"
            continue
        elif not mains[r.id]:
            r.why = "not judged: it has only side, currency and shared compounds"
            continue
        elif r.id not in off and unresolved(pw, r.inputs + r.outputs):
            r.why = "not judged: a main compound has no KEGG id"
            continue
        elif _borrowed(judged(r)) and mains[r.id] & set(link):
            r.why = "no link: marked as another pathway's, and it supplies no step of this one"
        else:
            r.why = "no link: no chain of its main compounds reaches the subject or a step that belongs"
        if r in solid and r.id not in summed:
            r.scoped, r.status = r.status, "possible"
            dashed.append(r.id)
            so = "it is" if r.id in claims else "it is taken for a step of another pathway:"
            pw.note(r.id, "info", f"Scope: {r.why}, so {so} possible (dashed, not in the SBML).")
    for r in pw.reactions:
        if words := next((x["why"] for x in said.get(r.id, []) if x["why"]), ""):
            r.why += f'; the model\'s own words: "{words}"'
    for t in pw.transports:
        t.why = next((f"it carries {pw.compound(c).name}, which ties to {link[c]}" for c in t.cargo if c in link),
                     "no link found; a transport is not dashed")
    return dashed


def _no_gene(note: str) -> bool:
    """The record was held for want of a gene. A gene check by EC needs a full number: with 1.2.1.- none was looked for, so that
    note says nothing."""
    return NAMED in note or bool(NOGENE.search(note) and FULLEC.search(note))


def dash_unconfirmed(pw: Pathway) -> list[str]:
    """Product owner, 2026-12-23: a solid step with no database record and no Rhea match is `possible`. Run after the last
    mark(): inside it the search loop's turns would see these steps dashed, and a database step they link would fall with them.
    A summary step a database backs is shown again when a step it sums up is dashed here. Returns the dashed ids."""
    dashed = []
    for s in pw.reactions + pw.transports:
        if s.status != "possible" and not getattr(s, "rhea", None) and not any(e.kind == "db" and not _no_gene(e.note or "") for e in s.evidence):
            s.status, s.unconfirmed = "possible", True
            dashed.append(s.id)
            names, missed = step_missed(pw, s.id)
            none = "" if set(names) - {"KEGG"} else " and no Rhea match"  # Rhea was not asked, so no answer of its is claimed
            said = ("Every database record on this step says the organism has no gene for it" if any(e.kind == "db" for e in s.evidence)
                    else f"This step carries no database record{none}")
            pw.note(s.id, "info", f"{missed}{said}, so it is possible and left out of the SBML.")
    for r in pw.reactions:
        if r.status != "possible" and (gone := [i for i in r.summary_of if i in dashed]):
            r.summary_of = []
            pw.run["summary_steps"] = [i for i in pw.run.get("summary_steps", []) if i != r.id]
            pw.notes = [n for n in pw.notes if not (n.about == r.id and n.text.startswith("Summary step:"))
                        and not n.text.startswith(f"This regulation points at the summary step {r.id},")]
            pw.note(r.id, "info", f"This summary step carries a database record and there is none on {', '.join(gone)}, which it sums up, "
                                  "so it is shown as a step of its own again.")
    if dashed and any(r.scoped for r in pw.reactions) and all(s.status == "possible" for s in pw.reactions + pw.transports):
        mark(pw)  # job 235: the steps it linked to are the ones dashed here; it ends, a step dashed here is never raised by mark()
        return dashed + dash_unconfirmed(pw)
    return dashed


def _compared(pw: Pathway):
    """What a dashed step is compared with: the subject, the solid steps, and how one step reads against another."""
    goal, uses = _goal(pw), {}
    solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
    for p in (p for r in solid for p in r.inputs + r.outputs):
        uses[p.ref] = uses.get(p.ref, 0) + 1
    main = lambda r: main_compounds(pw, r, goal, uses)  # noqa: E731
    sides = lambda r: [main(r) & {p.ref for p in part} for part in (r.inputs, r.outputs)]  # noqa: E731
    bare = {c.inchikey[:14]: c.id for c in pw.compounds if c.inchikey and not c.kegg}  # "L,L-x" without a KEGG id is "x"
    key = lambda c: bare.get((pw.compound(c).inchikey or "")[:14]) or pw.compound(c).kegg or c  # noqa: E731
    shape = lambda r: {frozenset(map(key, side)) for side in sides(r)}  # noqa: E731  either direction
    return goal, solid, main, sides, key, shape


def _no_change(pw: Pathway, ins: set, outs: set, key) -> bool:
    """A compound, or a protein's residue, stands on both sides."""
    return bool(set(map(key, ins)) & set(map(key, outs))) or all(any(RESIDUE.match(pw.compound(c).name) for c in side) for side in (ins, outs))


def raise_joined(pw: Pathway, arrow: dict, lines: dict) -> list[str]:
    """Job 148, the rule of the header, with KEGG's arrows and module lines as inputs. The map record is the step's first source
    (a step a paper called unclear starts with the paper) and no source says "only possible". Returns the raised ids."""
    goal, solid, main, sides, key, shape = _compared(pw)
    belongs = [t for t in solid if not _borrowed(t) and (main(t) & goal or _curated(pw, t, _listed_only(t)))]
    cand = [(r, m[1]) for r in pw.reactions if r.status == "possible" and not r.summary_of and not r.scoped and r.evidence
            and r.evidence[0].db == "KEGG" and " genes for EC " in (note := r.evidence[0].note or "") and (m := MAP.search(note))
            and not any("only possible" in (e.note or "") for e in r.evidence)]
    have, raised = [shape(t) for t in solid], []
    for r, title in cand:
        ins, outs = sides(r)
        if (not ins or not outs or not _cites(r).keys() & arrow.keys()  # no arrow data: the direction is not checked
                or _no_change(pw, ins, outs, key) or shape(r) in have  # nothing changes, or a copy
                or _verdict(pw, r, arrow, _cites(r), lines)[0] == "opposite"):  # against KEGG's arrow
            continue
        for t in belongs:
            t_ins, t_outs = sides(t)
            fed = _shared(pw, outs, t_ins)
            if c := fed or _shared(pw, ins, t_outs):
                r.why = f"connected step of the neighbouring map {title}: it {'makes' if fed else 'uses'} {c.name}, which step {t.id} {'uses' if fed else 'makes'}"
                r.status, r.reversible = "filled", None
                pw.note(r.id, "info", f"Solid as a {r.why}; the organism has a gene for it.")
                have.append(shape(r))
                raised.append(r.id)
                break
    return raised


def _joins(pw: Pathway) -> list[tuple]:
    """The dashed steps of `connect`: (step, its KEGG source, the two compounds it joins)."""
    added = {d["reaction"]: d for d in pw.run.get("kegg_connect", {}).get("added", [])}
    out = []
    for r in pw.reactions:
        ev = next((e for e in r.evidence if JOIN in (e.note or "")), None)
        if ev is None or ev.accession not in added or r.status != "possible" or r.scoped or r.summary_of:
            continue
        named = {n: c.id for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) for n in (*c.synonyms, c.name)}
        ends = [named.get(added[ev.accession][x]) for x in ("from", "to")]
        if all(ends):
            out.append((r, ev, ends))
    return out


def raise_joins(pw: Pathway, arrow: dict, lines: dict) -> list[str]:
    """Job 177, the rule of the header. ``lines``: the module lines of the maps KEGG lists the joins' reactions on. The solid
    steps are read once, so a raised join ties no other. Returns the raised ids."""
    _, solid, main, sides, key, shape = _compared(pw)
    held = {key(c) for s in solid for c in main(s)}
    have, raised = [shape(t) for t in solid], []
    maps = "".join(f" KEGG map map{m}" for m in lines)  # how _verdict finds a step's module lines: a join names no map
    for r, ev, ends in _joins(pw):
        ins, outs = sides(r)
        pair = lambda side: [p for p in side if p.ref in ends]  # noqa: E731  the arrow must join the two, not one of them and another product
        seen = dataclasses.replace(r, inputs=pair(r.inputs), outputs=pair(r.outputs), evidence=[dataclasses.replace(ev, note=ev.note + maps)])
        if (any(key(c) not in held for c in ends) or _no_change(pw, ins, outs, key) or shape(r) in have
                or _verdict(pw, seen, arrow, _cites(r), lines)[0] != "same"):
            continue
        r.why = "it joins two compounds of solid steps, the way KEGG's arrow runs"
        r.status, r.reversible = "filled", None
        ev.note = ev.note.replace(JOIN, "; KEGG joins two compounds of solid steps here, the way its arrow runs")
        pw.note(r.id, "info", f"Solid: {r.why}; the organism has a gene for it.")
        have.append(shape(r))
        raised.append(r.id)
    return raised


def _join_drawn(pw: Pathway, f: Any) -> tuple[dict, dict]:
    """(arrows, module lines) of the maps in the KEGG entries of the joins' reactions; the overview maps do not count."""
    ids = ["rn:" + ev.accession for _, ev, _ in _joins(pw)]
    text = "".join(_get(f, "get/" + "+".join(ids[i:i + BATCH])) for i in range(0, len(ids), BATCH))
    maps = {n for n in re.findall(r"\brn(\d{5})\b", text) if not "01100" <= n < "01400"}
    arrow: dict = {}
    for n in sorted(maps):
        parse_kgml(_get(f, f"get/rn{n}/kgml"), arrow)
    return {x: v for x, v in arrow.items() if all(kind == "irreversible" for kind, _, _ in v)}, module_lines(f, maps, pw)  # as orient._own


def join_neighbours(pw: Pathway, f: Any) -> list[str]:
    """raise_joined() and raise_joins() after the last stage, with what KEGG draws. A map file of a map step that cannot be
    fetched raises before any step is changed; of a join, the joins stay dashed. A module that cannot be fetched is left out,
    with a note."""
    maps = {n for r in pw.reactions if r.status == "possible" for e in r.evidence for n in MAPNOTE.findall(e.note or "")}
    arrow: dict = {}
    for n in sorted(maps):
        parse_kgml(_get(f, f"get/rn{n}/kgml"), arrow)
    lines = module_lines(f, maps, pw)
    try:
        joins = _join_drawn(pw, f)
    except FetchError as e:
        joins = {}, {}
        pw.note("pathway", "warn", f"Joins: KEGG could not be reached ({e}), so the steps that join two compounds stay possible.")
    return raise_joined(pw, arrow, lines) + raise_joins(pw, *joins)
