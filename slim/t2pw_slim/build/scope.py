"""Scope (job 88): every reaction records why it belongs to the named pathway, and one that does not stays `possible`.

Only the working file is read. Nothing is judged without a compound that is the subject of the pathway's name. A step belongs
when it has the subject, cites a database record of this pathway, is a paper step not marked as another pathway's, or a chain
of main compounds (no side, currency or hub compound) links it to one of those. A step with no such reason is dashed only when
every main compound has a KEGG id; without ids two names for one compound look like no link. Judged over the whole pathway
each time: a step it dashed (``scoped`` keeps the status it had) comes back once a later step links it. It never raises any
other possible step. A transport gets a reason and is never dashed.

Job 92: a step of the search loop (``run["links"]``) whose id its go tool listed, with no paper quote and no record but Rhea's
(which has no pathway), is held to more, ids or not: it must share a main compound, by element or KEGG id, with a solid step that belongs (the step the model named is tried first), or
be a first step of an empty file. When the file has nothing to join, or the step has no main compound, the rule above judges.
Every other step is judged as above. The model's reason is shown for every step of the loop.

Job 101: a step with no reason gets one when a MetaCyc pathway of this name lists its Rhea or KEGG id (lookup/metacyc_member.py).
"""
from __future__ import annotations

from ..checks.off_route import _goal, main_compounds
from ..lookup.kegg_solid import MAP, own_map, unresolved
from ..model import Pathway, Reaction


LOOP = "the search loop"  # in the note of every source the loop added
GO = "the search loop (go list)"  # and of a source whose id the loop's go tool listed (llm/agent.py)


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


def _member(r: Reaction, listed: dict) -> str:
    """The MetaCyc pathway of this name that lists a Rhea or KEGG reaction the step cites."""
    return next((f"the MetaCyc pathway {m[1]} ({m[0]}) lists it ({e.accession})" for e in r.evidence
                 if e.db in ("Rhea", "KEGG") and (m := listed.get(e.accession))), "")


def _go_only(r: Reaction) -> bool:
    """A go list is all that backs the step."""
    return any(GO in (e.note or "") for e in r.evidence) and not any(
        e.kind == "paper" or (e.kind == "db" and e.db != "Rhea" and GO not in (e.note or "")) for e in r.evidence)


def _said(pw: Pathway) -> dict[str, list[dict]]:
    """{step id: the model's joins} for the steps of the search loop."""
    loop = {r.id for r in pw.reactions if any(LOOP in (e.note or "") for e in r.evidence)}  # an id can be used again
    return {i: ls for i, ls in (pw.run.get("links") or {}).items() if i in loop}


def _shared(pw: Pathway, a: set[str], b: set[str]):
    """The main compound both steps hold, by element or by KEGG id."""
    ids = {pw.compound(c).kegg for c in a} - {None, ""}
    return next((x for x in map(pw.compound, sorted(b)) if x.id in a or x.kegg in ids), None)


def restore(pw: Pathway) -> None:
    """Take back everything mark() wrote."""
    for r in pw.reactions:
        if r.scoped and r.status == "possible":
            r.status = r.scoped
        r.scoped = r.why = ""
    for t in pw.transports:
        t.why = ""
    pw.notes = [n for n in pw.notes if not n.text.startswith("Scope: ")]


def mark(pw: Pathway, listed: dict | None = None) -> list[str]:
    """Set every step's ``why`` and dash the solid reactions with no reason. Returns their ids.
    ``listed``: what metacyc_member.members() returned."""
    restore(pw)
    goal, said = _goal(pw), _said(pw)
    claims = {r.id: said[r.id] for r in pw.reactions if r.id in said and _go_only(r)}  # the steps the link rule covers
    if not goal and not said:
        for s in pw.reactions + pw.transports:
            s.why = "not judged: no compound of the pathway is its subject"
        return []
    link = {c: "the subject" for c in goal}  # compound -> what ties it here
    summed = {i for r in pw.reactions for i in r.summary_of}
    solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
    uses: dict[str, int] = {}
    for p in (p for r in solid for p in r.inputs + r.outputs):
        uses[p.ref] = uses.get(p.ref, 0) + 1
    mains = {r.id: main_compounds(pw, r, goal, uses) for r in pw.reactions}
    for r in pw.reactions:
        stated = r.scope == "core" and any(e.kind == "paper" for e in r.evidence)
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
    for r in pw.reactions:  # job 101, only now: a MetaCyc reason must not change which steps the link rule covers, so it only adds
        if not r.why and (why := _member(r, listed or {})):
            r.why = why
            for c in mains[r.id] if r.id in steps else ():
                link.setdefault(c, f"step {r.id}")
    found = True
    while found:  # walk out from what belongs, through solid steps only
        found = False
        for r in pw.reactions:
            if r.why:
                continue
            if r.id in claims:
                r.why = joined(r)
            elif shared := sorted(mains[r.id] & set(link)):
                r.why = f"it shares {pw.compound(shared[0]).name} with {link[shared[0]]}"
            if r.why:
                if r.id in steps:
                    found = True
                    for c in mains[r.id]:
                        link.setdefault(c, f"step {r.id}")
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
        elif unresolved(pw, r.inputs + r.outputs):
            r.why = "not judged: a main compound has no KEGG id"
            continue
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
