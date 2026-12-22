"""Scope (job 88): every reaction records why it belongs to the named pathway, and one that does not stays `possible`.

Only the working file is read. Nothing is judged without a compound that is the subject of the pathway's name. A step belongs
when it has the subject, cites a database record of this pathway, is a paper step not marked as another pathway's, or a chain
of main compounds (no side, currency or hub compound) links it to one of those. A step with no such reason is dashed only when
every main compound has a KEGG id; without ids two names for one compound look like no link. Judged over the whole pathway
each time: a step it dashed (``scoped`` keeps the status it had) comes back once a later step links it. It never raises any
other possible step. A transport gets a reason and is never dashed.
"""
from __future__ import annotations

from ..checks.off_route import _goal, main_compounds
from ..lookup.kegg_solid import MAP, own_map, unresolved
from ..model import Pathway, Reaction


def _curated(pw: Pathway, r: Reaction) -> str:
    """The database record of this pathway that the step already cites."""
    for e in r.evidence:
        note = e.note or ""
        if (e.db in ("Reactome", "Plant Reactome", "PlantCyc", "AraCyc") and " pathway " in note) or (
                e.db == "KEGG" and ("KEGG module M" in note or ((m := MAP.search(note)) and own_map(pw, m[1])))):
            return f"the {e.db} record of this pathway lists it ({e.accession})"
    return ""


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
    goal = _goal(pw)
    if not goal:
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
                 _curated(pw, r) or ("a paper states it; not marked as another pathway" if stated else ""))
    for r in solid:
        for c in mains[r.id] if r.why else ():
            link.setdefault(c, f"step {r.id}")
    found = True
    while found:  # walk out from what belongs, through solid steps only
        found = False
        for r in pw.reactions:
            if not r.why and (shared := sorted(mains[r.id] & set(link))):
                r.why = f"it shares {pw.compound(shared[0]).name} with {link[shared[0]]}"
                if r in solid:
                    found = True
                    for c in mains[r.id]:
                        link.setdefault(c, f"step {r.id}")
    dashed = []
    for r in (r for r in pw.reactions if not r.why):
        if not mains[r.id]:
            r.why = "not judged: it has only side, currency and shared compounds"
            continue
        if unresolved(pw, r.inputs + r.outputs):
            r.why = "not judged: a main compound has no KEGG id"
            continue
        r.why = "no link: no chain of its main compounds reaches the subject or a step that belongs"
        if r in solid and r.id not in summed:
            r.scoped, r.status = r.status, "possible"
            dashed.append(r.id)
            pw.note(r.id, "info", f"Scope: {r.why}, so it is taken for a step of another pathway: possible (dashed, not in the SBML).")
    for t in pw.transports:
        t.why = next((f"it carries {pw.compound(c).name}, which ties to {link[c]}" for c in t.cargo if c in link),
                     "no link found; a transport is not dashed")
    return dashed
