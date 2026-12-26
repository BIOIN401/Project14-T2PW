"""KEGG modules found from the pathway's own compounds (job 23), for the skipped-step check when the name finds none.

A coarse paper step ("GGPP -> phytoene -> lycopene") has no module named after the pathway ("Carotenoid biosynthesis"),
but KEGG module M00097 lists both GGPP and lycopene. A module that holds at least two of our main compounds can say
what lies between them; the caller applies the same organism-gene filter and the same anchor rule as for a name-found one.
"""
from __future__ import annotations

import re
from typing import Any, Iterator

from ..inputs.target import target_of
from ..llm.second_look import _norm
from ..model import Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg_parse import CID, _get, _q


def from_compounds(pw: Pathway, f: Any) -> Iterator[tuple[str, str, list[str]]]:
    """(module id, module name, names of our shared compounds), the module with most shared compounds first, ties in KEGG's
    (id) order. Our main compounds: a KEGG C id, in a reaction, not a side compound, not currency. One link call each."""
    from .kegg import _get, entries
    used = {p.ref for r in pw.reactions for p in r.inputs + r.outputs}
    mods: dict[str, list[str]] = {}
    try:
        for c in pw.compounds:
            if c.id in used and c.kegg and c.kegg[0] == "C" and not c.side and not is_currency(c.name, kegg=c.kegg):
                for line in _get(f, f"link/module/cpd:{c.kegg}").splitlines():
                    mid = line.partition("\t")[2].split(":")[-1].strip()
                    if mid.startswith("M") and c.name not in mods.setdefault(mid, []):
                        mods[mid].append(c.name)
        ranked = sorted((m for m in mods if len(mods[m]) >= 2), key=lambda m: (-len(mods[m]), m))
        names = entries(f, "md", ranked)
    except FetchError as e:
        pw.note("pathway", "warn", f"KEGG check: KEGG modules could not be searched from the pathway's compounds ({e}).")
        return
    for mid in ranked:
        yield mid, " ".join(names.get(mid, {}).get("NAME", [mid])), mods[mid]


CAP = 10 # modules tried from the compounds
MARK = re.compile(r"(?<![a-z0-9])(dl|d|l)-(?=\w)")  # a D-, L- or DL- written in a name ("vitamin D" has none)


def unmarked(name: str) -> tuple[str, list[str]]:
    """(the name without its D/L marks and its alpha-/beta-, the marks in order)."""
    s = re.sub(r"\b(alpha|beta)-", "", name.casefold())
    return _norm(MARK.sub(" ", s)), MARK.findall(s)


def isomers(name: str, found: str) -> tuple[set[str], set[str]]:
    """From KEGG find/compound text: (ids of the compound ``name`` writes, ids of it under other D/L marks only)."""
    key, marks = unmarked(name)
    mine, theirs = set(), set()
    for line in found.splitlines():
        cid, _, names = line.partition("\t")
        for k, m in map(unmarked, names.split(";")):
            if k == key and "dl" not in m and len(m) == len(marks):  # fewer marks than KEGG writes is not the other isomer
                (mine if m == marks else theirs).add(cid.split(":")[-1])
    return mine, theirs - mine


def other_mark(name: str, names: list[str]) -> bool:
    """``names`` write the compound of ``name`` only under another D/L mark (``isomers``); a DL- name is no isomer of anything."""
    return "dl" not in unmarked(name)[1] and bool(isomers(name, "\t" + ";".join(names))[1])


def other_isomer(f: Any, pathway: str, path: str) -> bool:
    """A module or map (``path``: its get/ or link/cpd/ request) holds the stereoisomer of a compound the pathway name marks
    D or L, and not that compound: it is the other compound's route. A name with no mark asks nothing."""
    for part in target_of(pathway).split(" and "):
        key, marks = unmarked(part)
        if marks and "dl" not in marks:
            mine, theirs = isomers(part, _get(f, "find/compound/" + _q(key)))
            if theirs and (ids := set(CID.findall(_get(f, path)))) & theirs and not ids & mine:
                return True
    return False


def holds(goal: set, text: str) -> bool:
    """A module (``text``: its KEGG entry) has one of the compounds ``goal`` (KEGG ids) on a side of its reaction chain."""
    from .kegg_parse import parse_module
    return any(goal & {*left, *right} for _, left, right in parse_module(text)[0])


def with_subject(pw: Pathway, f: Any, cands: Any, between: bool) -> Iterator[tuple]:
    """Job 179: the candidate modules ``_frame`` may take. An abstract-only paper says little, so the skipped-step check then takes
    steps only from a module that holds the pathway's subject; where no subject is known, from none."""
    if not between or all(p.text_source != "abstract_only" for p in pw.papers):
        yield from cands
        return
    from ..checks.off_route import _goal
    goal = {pw.compound(i).kegg for i in _goal(pw)} - {"", None}
    if not goal:
        pw.note("pathway", "info", "KEGG check: no module was tried for skipped steps: the paper is an abstract only and the pathway's subject has no known KEGG id.")
        return
    for c in cands:
        if holds(goal, _get(f, "get/" + c[0])):
            yield c
        else:
            pw.note("pathway", "info", f"KEGG check: module {c[0]} ({c[1]}) was skipped: the paper is an abstract only and the module does not hold the pathway's subject.")


def ortho_steps(f: Any, code: str, mid: str) -> dict[str, bool]:
    """{reaction id: does the organism have a gene for any ortholog the module lists for it}. Only for steps with orthologs
    listed (the caller falls back to the EC check for the rest). The EC check alone says yes to a bacterial-only step whose
    reaction entry also lists a plant enzyme's EC (M00097: R04787 is K10027 and K15745 only; ath has neither)."""
    from .kegg import BATCH, _get, parse_flat
    lines = (parse_flat(_get(f, "get/" + mid)) or [{}])[0].get("ORTHOLOGY", [])
    rows = [(re.findall(r"K\d{5}", m[1]), m[2].split()) for ln in lines if (m := re.match(r"(\S+)\s+.*\[RN:([^\]]*)\]", ln))]
    ks = sorted({k for kk, _ in rows for k in kk})
    has = {ln.partition("\t")[0][3:] for i in range(0, len(ks), BATCH)
           for ln in _get(f, f"link/{code}/" + "+".join("ko:" + k for k in ks[i:i + BATCH])).splitlines() if "\t" in ln}
    out: dict[str, bool] = {}
    for kk, rns in rows:
        for rn in rns:
            out[rn] = out.get(rn, False) or any(k in has for k in kk)
    return out


def whole(text: str, has: dict[str, bool]) -> bool:
    """Every step of a module (``text``: its KEGG entry) that lists orthologs has a gene for one of its reactions (``has``:
    ``ortho_steps``). A step with no ortholog (a spontaneous one) does not count against it. Not whole: a REACTION line the parser
    cannot read (that step cannot be judged), no step at all, or no step that lists an ortholog."""
    from .kegg_parse import parse_flat, parse_module
    route = parse_module(text)[0]
    judged = [rns for rns, _, _ in route if has.keys() & set(rns)]
    lines = (parse_flat(text) or [{}])[0].get("REACTION", [])
    return len(route) == len(lines) and bool(judged) and all(any(has.get(r) for r in rns) for rns in judged)


def rivals(way: str, whole_ids: set[str], texts: dict[str, str]) -> set[str]:
    """Job 79: the modules of ``texts`` ({id: KEGG entry}) held only in part that share, with a whole one, the end the name fixes:
    what a breakdown starts from (``way`` "break"), else what a synthesis makes. Another route to the same job, not a piece of it."""
    from .kegg_parse import parse_module
    ends = {m: set(r[0][1] if way == "break" else r[-1][2]) if (r := parse_module(x)[0]) else set() for m, x in texts.items()}
    return {m for m in ends if m not in whole_ids and any(ends[m] & ends.get(w, set()) for w in whole_ids)}


def also_named(pw: Pathway, f: Any, target: str, out: dict) -> list[tuple[str, str, list[str]]]:
    """Job 72: the other modules named for the pathway (an alternative route) that the organism has whole, as ``_frame`` takes a
    given module (see ``whole``). A module it has in part would add another organism's route."""
    from .kegg import _get, modules, organism_code, search
    code = organism_code(f, pw.organism) if pw.organism else None
    got: dict[str, tuple[str, str, list[str]]] = {}
    for name, t in (out.get("search") or [(pw.name, target)]) if code else []:
        for mid, mname in modules(search(f, "module", t), name):
            # job 102: filtered here too, since a ``given`` module that _frame refused would send _frame on to the maps
            if mid != out["id"] and mid not in got and not other_isomer(f, pw.name, "get/" + mid) and whole(_get(f, "get/" + mid), ortho_steps(f, code, mid)):
                got[mid] = (mid, mname, [])
    return list(got.values())


def between(pw: Pathway, f: Any, target: str) -> dict:
    """The skipped-step check when the name found no usable module: apply the modules that hold two of our compounds, best
    first (most shared compounds, then most steps the organism has an ortholog gene for, then module id), up to CAP. Each
    adds only what lies between or is lumped by steps we have, and an earlier module's steps are ours by then."""
    from .kegg import _frame, organism_code
    cands = list(from_compounds(pw, f))
    if not cands:
        pw.note("pathway", "info", f'KEGG check: KEGG has no module for "{target}" by name or by this pathway\'s compounds, so no '
                "skipped step was looked for.")
        return {}
    outs, runs = [], []
    try:
        code = organism_code(f, pw.organism) if pw.organism else None
        cands.sort(key=lambda c: (-len(c[2]), -sum(ortho_steps(f, code, c[0]).values()) if code else 0))
        for c in cands[:CAP]:
            outs.append(_frame(pw, f, target, True, c) or {})
            runs += pw.run.pop("kegg_between", [])
    except FetchError as e:  # what the earlier modules added stays, and is returned so its elements get looked up
        pw.note("pathway", "warn", f"KEGG check: KEGG could not be reached ({e}); the modules tried before it are kept.")
    pw.run["kegg_between"] = runs
    return {"added": sum(o.get("added", 0) for o in outs), "modules": [o["id"] for o in outs if o]}
