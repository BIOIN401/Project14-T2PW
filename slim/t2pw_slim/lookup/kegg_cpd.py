"""KEGG modules found from the pathway's own compounds (job 23), for the skipped-step check when the name finds none.

A coarse paper step ("GGPP -> phytoene -> lycopene") has no module named after the pathway ("Carotenoid biosynthesis"),
but KEGG module M00097 lists both GGPP and lycopene. A module that holds at least two of our main compounds can say
what lies between them; the caller applies the same organism-gene filter and the same anchor rule as for a name-found one.
"""
from __future__ import annotations

import re
from typing import Any, Iterator

from ..model import Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg_solid import _way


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
            if mid != out["id"] and mid not in got and whole(_get(f, "get/" + mid), ortho_steps(f, code, mid)):
                got[mid] = (mid, mname, [])
    return list(got.values())


def title_in(name: str, title: str) -> bool:
    """Job 99: ``title`` before "=>", making and breaking words aside, is two main words or more, all in ``name``, and no other way."""
    from .kegg import main_words
    own = main_words(re.sub(r"(?i)\b(biosynthesis|synthesis|degradation|catabolism|anabolism|pathway|cycle)\b", " ", title.split("=>")[0]))
    return len(own) > 1 and own <= main_words(name) and not (_way(name) and _way(title) not in ("", _way(name)))


def titled(pw: Pathway, f: Any, first: Any) -> list[tuple[str, str, list[str]]]:
    """Job 99: the modules titled inside the pathway name (``title_in``) that the organism has whole, ``first`` (already taken) aside."""
    from .kegg import _get, organism_code
    code = organism_code(f, pw.organism) if pw.organism else None
    rows = [ln.split("\t", 1) for ln in (_get(f, "list/module").splitlines() if code else []) if "\t" in ln]
    return [(m, n, []) for m, n in rows if m != first and title_in(pw.name, n) and whole(_get(f, "get/" + m), ortho_steps(f, code, m))]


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
