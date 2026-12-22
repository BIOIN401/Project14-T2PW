"""Scope (job 88): every reaction records why it belongs to the named pathway, and one that does not stays `possible`.

The record is the reactions of the KEGG modules and maps that are the pathway's own by name. Nothing is judged without one:
by compound names alone the rule dashed real steps about one time in five (ERRORS.md A69). A step belongs when it names the
subject, a record holds it, a paper states it as a core step, or a chain of main compounds (no side, currency or hub
compound) links it to the subject, the record or one of those. A step with no such reason is dashed only when every main
compound has a KEGG id, so that it could have been compared. Judged over the whole pathway each time: a step it dashed
(``scoped`` keeps the status it had) comes back once a later step links it. It never raises any other possible step.
"""
from __future__ import annotations

import re
from typing import Any

from ..checks.off_route import _goal, main_compounds
from ..inputs.target import target_of
from ..lookup.http import FetchError
from ..lookup.kegg import modules, pick_map
from ..lookup.kegg_parse import _get, entries, equation, parse_module, search
from ..lookup.kegg_solid import MAP, own_map, unresolved
from ..model import Pathway, Reaction


def record(pw: Pathway, f: Any) -> list[tuple[str, set, set]]:
    """[(citation, left KEGG ids, right KEGG ids)] of the reactions of the pathway's own modules and maps; [] with none."""
    ids: dict[str, str] = {}
    target = target_of(pw.name)
    for t in dict.fromkeys(x for x in [target, *target.split(" and ")] if x and f is not None):  # "arginine and proline": each too
        for mid, title in list(modules(search(f, "module", t), pw.name))[:4]:
            for rids, _frm, _to in parse_module(_get(f, "get/" + mid))[0]:
                for x in rids:
                    ids.setdefault(x, f"module {mid} ({title})")
        for m, title, *_ in pick_map(pw, search(f, "pathway", t), t)[:3]:
            if own_map(pw, title):
                for x in re.findall(r"R\d{5}", _get(f, f"link/rn/{m}")):
                    ids.setdefault(x, f"map {m} ({title})")
    out = []
    for rid, v in (entries(f, "rn", list(ids)) if ids else {}).items():
        left, right = equation(" ".join(v.get("EQUATION", [])))
        out.append((f"KEGG {ids[rid]} has it as {rid}", {c for c, _ in left}, {c for c, _ in right}))
    return out


def _curated(pw: Pathway, r: Reaction) -> str:
    """The database record of this pathway that the step already cites."""
    for e in r.evidence:
        note = e.note or ""
        if (e.db in ("Reactome", "Plant Reactome", "PlantCyc", "AraCyc") and " pathway " in note) or (
                e.db == "KEGG" and ("KEGG module M" in note or ((m := MAP.search(note)) and own_map(pw, m[1])))):
            return f"the {e.db} record of this pathway lists it ({e.accession})"
    return ""


def restore(pw: Pathway) -> None:
    """Take back everything judge() wrote."""
    for r in pw.reactions:
        if r.scoped and r.status == "possible":
            r.status = r.scoped
        r.scoped = r.why = ""
    pw.notes = [n for n in pw.notes if not n.text.startswith("Scope: ")]


def judge(pw: Pathway, f: Any) -> list[str]:
    """Fetch the record and mark(). Returns the ids it dashed."""
    try:
        return mark(pw, record(pw, f))
    except FetchError as e:
        restore(pw)
        pw.note("pathway", "warn", f"Scope: KEGG could not be reached ({e}), so no step was judged.")
        return []


def mark(pw: Pathway, rec: list[tuple[str, set, set]]) -> list[str]:
    """Set every reaction's ``why`` from the record and dash the solid ones with no reason."""
    restore(pw)
    goal = _goal(pw)
    listed = {c for _, a, b in rec for c in a | b}
    link = {c.id: "the pathway's KEGG record" for c in pw.compounds if c.kegg in listed}  # compound -> what ties it here
    link.update({c: "the subject" for c in goal})
    if not rec or not link:
        for r in pw.reactions:
            r.why = ("not judged: no KEGG module or map is named for this pathway" if not rec else
                     "not judged: no compound of the pathway is in its KEGG record")
        return []
    summed = {i for r in pw.reactions for i in r.summary_of}
    solid = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
    uses: dict[str, int] = {}
    for p in (p for r in solid for p in r.inputs + r.outputs):
        uses[p.ref] = uses.get(p.ref, 0) + 1
    mains = {r.id: main_compounds(pw, r, goal, uses) for r in pw.reactions}
    kegg = lambda parts, ms: {pw.compound(p.ref).kegg for p in parts if p.ref in ms} - {None, ""}  # noqa: E731
    for r in pw.reactions:
        ins, outs = kegg(r.inputs, mains[r.id]), kegg(r.outputs, mains[r.id])
        held = next((why for why, a, b in rec if (ins & a and outs & b) or (ins & b and outs & a)), "")
        stated = r.scope == "core" and any(e.kind == "paper" for e in r.evidence)
        r.why = (f"it has {pw.compound(min(mains[r.id] & goal)).name}, the pathway's subject" if mains[r.id] & goal else
                 _curated(pw, r) or held or ("a paper states it as a step of this pathway" if stated else ""))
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
        if not mains[r.id] or unresolved(pw, r.inputs + r.outputs):
            r.why = "not judged: a main compound has no KEGG id, or it has none"
            continue
        r.why = "no link: no chain of its main compounds reaches the subject, the pathway's KEGG record or a step that belongs"
        if r in solid and r.id not in summed:
            r.scoped, r.status = r.status, "possible"
            dashed.append(r.id)
            pw.note(r.id, "info", f"Scope: {r.why}, so it is taken for a step of another pathway: possible (dashed, not in the SBML).")
    return dashed
