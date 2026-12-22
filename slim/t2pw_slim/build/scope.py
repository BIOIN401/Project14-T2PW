"""Scope (job 88): every reaction records why it belongs to the named pathway, and one that does not stays `possible`.

Only the working file is read. Nothing is judged without a compound that is the subject of the pathway's name. A step belongs
when it has the subject, cites a database record of this pathway, is a paper step not marked as another pathway's, or a chain
of main compounds (no side, currency or hub compound) links it to one of those. A step with no such reason is dashed only when
every main compound has a KEGG id; without ids two names for one compound look like no link. Judged over the whole pathway
each time: a step it dashed (``scoped`` keeps the status it had) comes back once a later step links it. It never raises any
other possible step. A transport gets a reason and is never dashed.

Job 92: a database step the search loop added (``run["links"]``, no paper evidence) needs the model's link instead, unless it has the
subject: a solid step that holds the named main compound, which the new step holds too, or the subject for the first steps of an
empty file. Without one it is dashed, ids or not. Steps of papers and of the frame are judged as above.
"""
from __future__ import annotations

import re

from ..build.merge import name_key
from ..checks.off_route import _goal, main_compounds
from ..lookup.kegg_solid import MAP, own_map, unresolved
from ..model import Pathway, Reaction


LOOP = "the search loop"  # in the note of every database source the loop added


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


def _claims(pw: Pathway) -> dict[str, list[dict]]:
    """{step id: the model's links} for the steps the link rule covers, followed through the joins made after the loop."""
    alias = {j["joined"]: j["kept"] for j in pw.run.get("rejoined", [])}

    def now(i: str) -> str:
        while i in alias:
            i = alias[i]
        return i
    raw = pw.run.get("links") or {}
    out = {i: [{**x, "to": now(x["to"])} for x in ls] for i, ls in raw.items()}
    for i, ls in list(out.items()):
        if now(i) != i and now(i) in out:
            out[now(i)] += ls
    loop = {r.id for r in pw.reactions if not any(e.kind == "paper" for e in r.evidence)
            and any(LOOP in (e.note or "") for e in r.evidence)}  # an id can be used again after a join
    return {i: ls for i, ls in out.items() if i in loop}


def _key(name: str) -> str:
    return name_key(re.sub(r"^(l|d|dl)-", "", name.strip().casefold()))


def _shared(pw: Pathway, a: set[str], b: set[str], via: str):
    """The main compound of the named step (``b``) that the file calls ``via`` and the new step (``a``) holds too."""
    for x in (pw.compound(c) for c in b):
        if _key(via) in {_key(n) for n in [x.name, *x.synonyms]} and any(
                c == x.id or (x.kegg and pw.compound(c).kegg == x.kegg) for c in a):
            return x
    return None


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
    goal, claims = _goal(pw), _claims(pw)
    if not goal and not claims:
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

    def joined(r: Reaction) -> str:
        """The first of the model's links that holds. A step it names counts once it has a reason, or is one this rule never dashes."""
        for x in claims[r.id]:
            if x["to"] == "subject" and x["first"]:
                return "it is a first step and joins the subject"
            t = steps.get(x["to"])
            if t and t is not r and (t.why or (t.id not in claims and not dashable(t))) and (c := _shared(pw, mains[r.id], mains[t.id], x["via"])):
                return f"it joins step {t.id} through {c.name}"
        return ""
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
        if r.id in claims:
            x = next((x for x in claims[r.id] if x["to"] or x["via"]), None)
            r.why = "no link: " + (f"the step the model named ({x['to'] or 'none'}, through {x['via'] or 'no compound'}) is not a solid "
                                   "step that shares that main compound with it" if x else "the model named no step it joins")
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
        if words := next((x["why"] for x in claims.get(r.id, []) if x["why"]), ""):
            r.why += f'; the model\'s own words: "{words}"'
    for t in pw.transports:
        t.why = next((f"it carries {pw.compound(c).name}, which ties to {link[c]}" for c in t.cargo if c in link),
                     "no link found; a transport is not dashed")
    return dashed
