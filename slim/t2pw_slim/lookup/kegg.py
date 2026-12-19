"""A KEGG frame for a pathway whose paper is blocked (ERRORS.md A7).

Used by run.py (``frame``) when any paper was read as its abstract only (ERRORS.md A8). The route comes from a KEGG module (an ordered,
directed chain of reactions) whose name and product match the pathway name; with no module, from the reactions of the
KEGG map, which are undirected and broader than the route, so those steps are only `possible`. Reactions, compounds
and the organism's genes come from rest.kegg.jp through the cached fetcher. A step the abstract already gave is joined
(KEGG evidence added, the paper's place, enzyme and status kept), never duplicated. Every KEGG step is `filled`, with
db evidence "KEGG", the module or map id in its note, and the reaction id as its accession.
Every other run gets the skipped-step check (``between``, after the compound ids): a module step that lies between two
steps we have, or that one of our lumped steps (A -> C) skips (A -> B -> C), is added; nothing of ours is changed.
"""
from __future__ import annotations

import re
from typing import Any, Optional
from urllib.parse import quote

from ..build.merge import Merger, _add_ev, name_key
from ..build.name_join import pairs
from ..build.summary import _chain
from ..inputs.target import target_of
from ..llm.schema import Enzyme, Part, Step
from ..llm.second_look import _norm
from ..model import Evidence, Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg_cpd import between as between_modules, ortho_steps
from .kegg_map import on_route

BASE = "https://rest.kegg.jp/"
BATCH = 10      # entries per get/link call
MAX_STEPS = 40  # reactions of one module
MAP_CAP = 25    # reactions taken from a map (they are only possible steps)
MAX_GENES = 3   # genes listed per EC number
KEEP = {"ENTRY", "NAME", "EQUATION", "ENZYME", "REACTION", "ORTHOLOGY", "RCLASS"}  # a module also lists 7000 organisms: skipped
CID = re.compile(r"[CG]\d{5}")


def _q(s: str) -> str:
    return quote(s).replace("%20", "+")


def _get(f: Any, path: str) -> str:
    return f.get_text(BASE + path) or ""


def _t(s: str) -> str:
    return re.sub(r"^(l|d|dl) ", "", _norm(s))


def parse_flat(text: str) -> list[dict[str, list[str]]]:
    """KEGG flat files (entries end with ///) -> one {KEY: [lines]} per entry, only the keys in KEEP."""
    out = []
    for blob in text.split("\n///"):
        d: dict[str, list[str]] = {}
        key = ""
        for line in blob.splitlines():
            if line.strip() and line[0] != " ":
                key, _, rest = line.partition(" ")
                if key in KEEP:
                    d.setdefault(key, []).append(rest.strip())
            elif line.strip() and key in KEEP:
                d[key].append(line.strip())
        if d:
            out.append(d)
    return out


def entries(f: Any, prefix: str, ids: list[str]) -> dict[str, dict[str, list[str]]]:
    """get/<prefix>:<id>+... in batches of 10: {id: entry}."""
    out: dict[str, dict[str, list[str]]] = {}
    for i in range(0, len(ids), BATCH):
        for e in parse_flat(_get(f, "get/" + "+".join(f"{prefix}:{x}" for x in ids[i:i + BATCH]))):
            out[e["ENTRY"][0].split()[0]] = e
    return out


def parse_module(text: str) -> tuple[list[tuple[list[str], list[str], list[str]]], dict[str, str]]:
    """([(reaction ids, from compounds, to compounds)] in route order, {reaction id: enzyme name})."""
    es = parse_flat(text)
    e = es[0] if es else {}
    route = []
    for line in e.get("REACTION", []):
        m = re.match(r"(R\d{5}(?:,R\d{5})*)\s+(.*?)\s*->\s*(.*)$", line)
        if m:
            route.append((m[1].split(","), CID.findall(m[2]), CID.findall(m[3])))
    named = []
    for line in e.get("ORTHOLOGY", []):
        m = re.match(r"\S+\s+(.+?)\s*(?:\[EC:[^\]]*\])?\s*\[RN:([^\]]*)\]", line)
        if m:
            named.append((m[1], m[2].split()))
    enz: dict[str, str] = {}
    for name, rns in named:
        for rn in rns:
            enz.setdefault(rn, name)
    return route, enz


def equation(eq: str) -> tuple[list[tuple[str, Optional[float]]], list[tuple[str, Optional[float]]]]:
    def side(s: str) -> list[tuple[str, Optional[float]]]:
        out = []
        for t in s.split(" + "):
            m = re.search(r"(?:(\d+)\s+)?\b([CG]\d{5})", t)
            if m:
                out.append((m[2], float(m[1]) if m[1] else None))
        return out
    left, _, right = eq.partition("<=>")
    return side(left), side(right)


def modules(rows: list[list[str]], name: str):
    """The modules whose name is about the target, in KEGG's order: a biosynthesis name needs a module that makes it (its
    product is the target), a degradation name one that starts from it, any other name either. A module whose name says
    neither (M00047 "Creatine pathway") also fits a biosynthesis or degradation name when its subject is the target."""
    target = _t(target_of(name))
    bio, deg = re.search(r"(?i)synthesis|anabolism", name), re.search(r"(?i)degradation|catabolism", name)
    for mid, mname in rows:
        parts = [p.strip() for p in mname.split("=>")]
        subj = _t(re.sub(r"(?i)\b(biosynthesis|synthesis|degradation|catabolism|pathway|cycle)\b", " ", parts[0].split(",")[0]))
        made, uses = len(parts) > 1 and _t(parts[-1]) == target, subj == target
        kind_ok = ("biosynthesis" in mname.lower()) if bio else ("degradation" in mname.lower()) if deg else True
        plain = (bio or deg) and not re.search(r"(?i)synthesis|degradation|catabolism|anabolism", mname)
        if (kind_ok and ((uses if deg else made) or (not bio and not deg and (made or uses)))) or (plain and uses):
            yield mid, mname


def pick_module(rows: list[list[str]], name: str) -> Optional[tuple[str, str]]:
    return next(modules(rows, name), None)


def module_ecs(f: Any, mid: str) -> list[str]:
    route, _ = parse_module(_get(f, "get/" + mid))
    rn = entries(f, "rn", [x for r in route[:MAX_STEPS] for x in r[0]])
    return list(dict.fromkeys(x for v in rn.values() for ln in v.get("ENZYME", []) for x in ln.split()))


def organism_code(f: Any, organism: str) -> Optional[str]:
    """KEGG organism code through find/genome (list/organism answers HTTP 400 today): the exact species name, else the
    first strain listed (Escherichia coli gives eco, the K-12 reference)."""
    want, first = organism.casefold().strip(), None
    for line in _get(f, "find/genome/" + _q(organism)).splitlines():
        code, _, nm = line.partition("\t")[2].partition("; ")
        if code and nm.split(" (")[0].casefold() == want:
            return code
        if code and first is None and nm.casefold().startswith(want + " "):
            first = code
    return first


def genes(f: Any, code: str, ecs: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for i in range(0, len(ecs), BATCH):
        for line in _get(f, f"link/{code}/" + "+".join("ec:" + e for e in ecs[i:i + BATCH])).splitlines():
            ec, _, g = line.partition("\t")
            if g and len(out.setdefault(ec[3:], [])) < MAX_GENES:
                out[ec[3:]].append(g.split(":", 1)[-1])
    return out


def locate(pw: Pathway, ends: list[tuple[Optional[set[str]], Optional[set[str]]]]) -> tuple[set[int], dict[str, tuple[int, int]]]:
    """Which steps of an ordered database route do our reactions cover? ``ends[i]`` is (main inputs, main outputs) of step i
    as ids of our compounds, None where we do not know one of them; any source with an ordered route can use this (job 17).
    Returns (the indexes of steps one of our reactions matches exactly, {our reaction id: (i, j)}) where a reaction that
    matches no single step starts like step i and ends like step j > i: our lumped A -> C for the route's A -> B -> C. The
    shortest such span is taken. A reaction that a chain of our own steps already sums up (build/summary.py) is no lump:
    the chain is there under other names, and the route's steps would only repeat it."""
    sides = {r.id: ({p.ref for p in r.inputs}, {p.ref for p in r.outputs}) for r in pw.reactions}
    steps = [r for r in pw.reactions if r.status != "possible"]
    hit, lumps = set(), {}
    for rid, (ins, outs) in sides.items():
        exact = {i for i, (a, b) in enumerate(ends) if a and b and a <= ins and b <= outs}
        starts = [i for i, (a, _) in enumerate(ends) if a and a <= ins]
        spans = [(j - i, i, j) for i in starts for j, (_, b) in enumerate(ends) if j > i and b and b <= outs]
        hit |= exact
        if not exact and spans and not _chain(pw, pw.by_id()[rid], steps):  # type: ignore[arg-type]
            lumps[rid] = min(spans)[1:]
    return hit, lumps


def frame(pw: Pathway, f: Any, between: bool = False) -> dict:
    """Add the KEGG steps. Returns {} when KEGG gave nothing (a note says why), else what was done.
    between: the skipped-step check (ERRORS.md A8, job 14, job 17), for a run the frame did not cover: module steps only,
    and only a step that lies between two module steps the pathway already has, or that a step of ours lumps (A -> C for
    the module's A -> B -> C). Our steps are never touched."""
    target = target_of(pw.name)
    if not target:
        pw.note("pathway", "info", "KEGG frame: the pathway name has no molecule to search KEGG for.")
        return {}
    try:
        out = _frame(pw, f, target, between)
        if out is not None:
            return out
        return between_modules(pw, f, target)  # job 23: the name gave no usable module
    except FetchError as e:
        pw.note("pathway", "warn", f"KEGG frame: KEGG could not be reached ({e}), so no step was taken from it.")
        return {}


def _frame(pw: Pathway, f: Any, target: str, between: bool = False, given: Any = None) -> Optional[dict]:
    """given: a module (id, name, our compounds it holds) found from the pathway's compounds, used instead of the name search.
    None: between, and the name gave no usable module."""
    code = organism_code(f, pw.organism) if pw.organism else None
    if not code:
        pw.note("pathway", "info", f'KEGG frame: no KEGG organism code for "{pw.organism}", so no genes are listed.')
    q = _q(re.sub(r"^(l|d|dl)-", "", target, flags=re.I))  # job 25: KEGG find has no hit for "d-galactose", only "galactose"
    rows = [ln.split("\t") for ln in _get(f, "find/module/" + q).splitlines() if "\t" in ln]
    mod, via = None, None
    # job 23: the skipped-step check, when the name finds no usable module, tries the modules that hold two of our compounds
    for cand in [given] if given else ((m, n, None) for m, n in modules(rows, pw.name)):
        if code and (ecs := module_ecs(f, cand[0])) and not genes(f, code, ecs):  # job 18: no gene in the organism: skipped
            pw.note("pathway", "info", f"KEGG frame: module {cand[0]} ({cand[1]}) was skipped: {code} has no gene for any of its steps.")
            continue
        mod, via = cand[:2], cand[2]
        break
    enz_names: dict[str, str] = {}
    if mod:
        route, enz_names = parse_module(_get(f, "get/" + mod[0]))
        route = route[:MAX_STEPS]
    elif between:  # a map is undirected, so it cannot say what lies between two steps
        return {} if given else None
    else:
        maps = [ln.split("\t") for ln in _get(f, "find/pathway/" + q).splitlines() if "\t" in ln]
        mod = next((m for m in maps if f" {_t(target)} " in f" {_t(m[1])} "), None)
        ids = list(dict.fromkeys(re.findall(r"R\d{5}", _get(f, f"link/rn/{mod[0]}")))) if mod else []
        route = [([x], [], []) for x in ids[:MAP_CAP]]
    if not mod or not route:
        pw.note("pathway", "info", f'KEGG frame: KEGG has no module or map with reactions for "{target}".')
        return {}
    mid, mname = mod
    is_module = mid.startswith("M")
    rn = entries(f, "rn", [x for r in route for x in r[0]])
    eqs = {k: equation(" ".join(v.get("EQUATION", []))) for k, v in rn.items()}
    cids = sorted({c for k in eqs for side in eqs[k] for c, _ in side} | {c for r in route for c in r[1] + r[2]})
    names: dict[str, list[str]] = {}
    for pre, grp in (("cpd", [c for c in cids if c[0] == "C"]), ("gl", [c for c in cids if c[0] == "G"])):
        for cid, e in entries(f, pre, grp).items():
            names[cid] = [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()]
    ecs = list(dict.fromkeys(x for v in rn.values() for ln in v.get("ENZYME", []) for x in ln.split()))
    gene = genes(f, code, ecs) if code and ecs else {}
    onroute: set[str] = set()
    if not is_module and code:  # job 18: map reactions that lead to the target, in KEGG's direction and with a gene, are steps
        ok = {k for k, v in rn.items() if any(gene.get(x) for ln in v.get("ENZYME", []) for x in ln.split())}
        cur = {c for c, ns in names.items() if ns and is_currency(ns[0])}
        # job 25: one route search per target, so one target (pantothenate) is not "already needed" for the other (CoA);
        # a target that is itself currency (CoA) is not skipped, or no reaction makes it
        aims = [{c for c, ns in names.items() if any(_t(n) == _t(t) for n in ns)} for t in target.split(" and ")]
        onroute = set().union(*(on_route(eqs, a, cur - a, ok) for a in aims))
    joins = [(a, b) for a, b, _ in pairs([n[0] for n in names.values() if n] + [c.name for c in pw.compounds])]
    joins += [(n[0], x) for n in names.values() for x in n[1:4]]
    m = Merger(pw, joins)
    for c in pw.compounds:
        for s in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
    # our compound for a KEGG compound: its KEGG id first (from ChEBI), then its name (job 17)
    known = lambda cid: next((c for c in pw.compounds if c.kegg == cid), None) or next(  # noqa: E731
        (c for n in names.get(cid, []) if (c := m.comp_by_key.get(m.keys.find(name_key(n))))), None)
    added = joined = 0

    def find(frm: list[str], to: list[str]):  # the pathway's own step for this route step, by its main compounds
        a, b = ({c.id for c in cs} if (cs := [known(x) for x in xs]) and None not in cs else None for xs in (frm, to))
        return a, b, next((r for r in pw.reactions if a and b and (
            (a <= {p.ref for p in r.inputs} and b <= {p.ref for p in r.outputs}) or
            (not is_module and a <= {p.ref for p in r.outputs} and b <= {p.ref for p in r.inputs}))), None)
    # job 23, between check: a step whose orthologs the organism has no gene for (by KO, not EC) cannot anchor or be added
    og = ortho_steps(f, code, mid) if between and is_module and code else {}
    nogene = lambda rns: bool(og) and all(og.get(r) is False for r in rns)  # noqa: E731
    hit, lumps = locate(pw, [(None, None) if nogene(r) else find(x, y)[:2] for r, x, y in route]) if between else (set(), {})
    anchors = hit | {i for span in lumps.values() for i in span}
    if between and len(anchors) < 2:
        if given:  # a module found from our compounds that matches fewer than 2 steps is no news
            return {}
        pw.run["kegg_between"] = [{"id": mid, "name": mname, "matched": len(anchors), "added": 0}]
        pw.note("pathway", "info", f"KEGG check: module {mid} ({mname}) has {len(route)} steps, but {len(anchors)} could be "
                "matched to this pathway's steps (by KEGG compound id, then by name), so no skipped step was looked for.")
        return {}
    if given:
        pw.note("pathway", "info", f"KEGG check: no usable KEGG module is named for \"{target}\"; module {mid} ({mname}) was found "
                f"from the pathway's compounds, not from its name: it holds {', '.join(given[2])}.")
    lo, hi, put = min(anchors, default=0), max(anchors, default=0), []
    for i, (rns, frm, to) in enumerate(route):
        _, made, old = find(frm, to)
        # a step that already makes this product is the same step under other names: no near-duplicate (job 14), unless
        # the step is the one of ours that lumps this part of the route
        lumper = {rid for rid, (a, b) in lumps.items() if a <= i <= b}
        dup = old is None and made and any(made & {p.ref for p in x.outputs} for x in pw.reactions if x.id not in lumper)
        if dup or (between and (old is not None or not lo <= i <= hi or nogene(rns))):
            continue  # first, so the check emits none of the frame's per-step notes for a step it never adds
        rid = next((x for x in rns if x in rn), None)
        if rid is None:
            pw.note("pathway", "info", f"KEGG frame: reaction {rns[0]} could not be read from KEGG and was skipped.")
            continue
        sides = []
        for x in (y for y in rns if y in rn):
            lf, rt = eqs[x]
            if is_module and set(to) & {c for c, _ in lf} and not set(frm) & {c for c, _ in lf}:
                lf, rt = rt, lf  # KEGG writes the equation either way round; the module gives the direction
            sides.append((lf, rt))
        left, right = sides[0]
        if len(sides) > 1:  # alternatives (R00985,R00986): only the molecules every one of them has; Rhea fills the rest
            left = [t for t in left if all(t[0] in {c for c, _ in s[0]} for s in sides)]
            right = [t for t in right if all(t[0] in {c for c, _ in s[1]} for s in sides)]
            pw.note("pathway", "info", f"KEGG frame: {', '.join(rns)} are alternatives for one step of {mid}; only the "
                    "molecules they share were kept, and Rhea may add the rest.")
        main = lambda xs: [c for c, _ in xs if names.get(c) and not is_currency(names[c][0])] or [c for c, _ in xs]  # noqa: E731
        frm, to = (frm, to) if is_module else (main(left), main(right))
        left, right = (sorted(x, key=lambda t: t[0] not in frm + to) for x in (left, right))  # the chain's molecule first
        old = find(frm, to)[2]
        ec = list(dict.fromkeys(x for y in rns if y in rn for ln in rn[y].get("ENZYME", []) for x in ln.split()))
        # a module step the organism has no gene for stays possible (job 18); no code or no EC: nothing to check
        orth = [og[x] for x in rns if x in og]  # the module's orthologs decide when it lists any for the step (job 23)
        sure = (is_module and (any(orth) if orth else not code or not ec or any(gene.get(x) for x in ec))) or rid in onroute
        why = f"KEGG {'module' if is_module else 'map'} {mid} ({mname}), reaction {rid}" + (f", EC {' '.join(ec)}" if ec else "")
        if is_module and not sure:
            why += f"; {code} has no gene for it, so it is only possible"
        if len(rns) > 1:
            why += f"; the {'module' if is_module else 'map'} also lists {', '.join(y for y in rns if y != rid)} for this step"
        if rid in onroute:
            why = f"from {why}; on a route to {target}"
        for x in ec:
            if gene.get(x):
                why += f"; {code} genes for EC {x}: {', '.join(gene[x])}"
        ev = Evidence(kind="db", db="KEGG", accession=rid, note=why)
        one = lambda x: gene[x][0] if len(gene.get(x, [])) == 1 and not gene[x][0].isdigit() else None  # noqa: E731  one locus only
        enz = [Enzyme(enz_names.get(rid) if i == 0 and enz_names.get(rid) else f"EC {x}", one(x), x) for i, x in enumerate(ec)] \
            or ([Enzyme(enz_names[rid])] if enz_names.get(rid) else [])
        if old is not None:  # the abstract has it: its place, enzyme and status stay
            _add_ev(old.evidence, ev)
            for z in enz if not old.enzymes else []:
                p = m.protein(z.name, z.gene, z.ec, ev)
                old.enzymes.append(p.id)
                old.ec += [x for x in ec if x not in old.ec]
            joined += 1
            continue
        part = lambda xs: [Part(known(c).name if known(c) else (names.get(c) or [f"KEGG {c}"])[0], k) for c, k in xs]  # noqa: E731
        was = {c.id for c in pw.compounds}
        statuses = {r.id: r.status for r in pw.reactions}
        m.add_step(Step(kind="reaction", inputs=part(left), outputs=part(right), enzymes=enz, place=None,
                        from_place=None, to_place=None, cargo=[], reversible=None if is_module or sure else True,
                        certainty="stated" if sure else "possible", quote="", scope="core"), ev)
        for r in pw.reactions:
            r.status = statuses.get(r.id, "filled" if sure else "possible")
        for c, _ in left + right:
            if (k := known(c)) is not None:
                k.kegg = k.kegg or c
                k.synonyms += [x for x in names.get(c, [])[1:4] if x != k.name and x not in k.synonyms]
                if k.id not in was and c not in frm + to:
                    k.side = True  # a cofactor or co-substrate of the route, not a link of the chain
        added += 1
        put.append((i, rid))
    for ours, (a, b) in lumps.items():  # the lumped step stays as it is; mark() in run.py turns it into a summary where it can
        got = [x for i, x in put if a <= i <= b]
        if got:
            pw.note(ours, "info", f"KEGG module {mid} ({mname}) reaches this step's product through {b - a + 1} steps; "
                    f"{', '.join(got)} were added from KEGG, and this step was kept as the paper gave it.")
    promoted = [x for _, x in put if x in onroute]
    out = {"id": mid, "name": mname, "kind": "module" if is_module else "map", "added": added, "joined": joined,
           "organism_code": code, **({"on_route": promoted} if onroute else {})}
    if between:  # not pw.run["kegg"]: that key means the whole frame ran
        pw.run["kegg_between"] = [out]
        if added:
            pw.note("pathway", "info", f"KEGG check: {added} step(s) that lie between steps the paper gives, or that a paper "
                    f"step lumps, came from KEGG module {mid} ({mname}); the paper's own steps were not changed.")
        else:
            pw.note("pathway", "info", f"KEGG check: {len(anchors)} of the {len(route)} steps of module {mid} ({mname}) match "
                    "this pathway's steps, and none of the module's steps between them is missing.")
        return out
    pw.run["kegg"] = out
    why = ("A paper was read as its abstract only, " if any(p.text_source == "abstract_only" for p in pw.papers) else
           "No paper was read, " if not pw.papers else "The name was searched without a paper given, ")
    pw.note("pathway", "info", f"{why}so {added} step(s) came from KEGG {out['kind']} {mid} ({mname})"
            + (f"; {joined} more were already in the paper text and now cite KEGG too" if joined else "")
            + ("." if is_module else f". A map is undirected and broader than the route: {len(promoted)} of them lie on a route to "
               f"{target} and are filled; the other {added - len(promoted)} are only possible (dashed, not in the SBML)."))
    return out


def look_up_added(pw: Pathway, f: Any, texts: Any, old_c: set[str], old_p: set[str]) -> None:
    """The compound and protein lookups for only what the check added (job 17). The other elements are hidden from the two
    passes, so nothing is looked up twice (no second evidence entry); chebi_families is merged, not rebuilt."""
    from . import abbrev, compounds, proteins
    all_c, all_p = pw.compounds, pw.proteins
    fam = {k: set(v) for k, v in (pw.run.get("chebi_families") or {}).items()}
    pw.compounds, pw.proteins = [c for c in all_c if c.id not in old_c], [p for p in all_p if p.id not in old_p]
    try:
        table = abbrev.expansions(texts)
        compounds.fill_compounds(pw, f, table)
        proteins.fill_proteins(pw, f, table)
    finally:
        pw.compounds = [c for c in all_c if c.id in old_c] + pw.compounds
        pw.proteins = [p for p in all_p if p.id in old_p] + pw.proteins
        for k, v in (pw.run.get("chebi_families") or {}).items():
            fam.setdefault(k, set()).update(v)
        pw.run["chebi_families"] = {k: sorted(v) for k, v in fam.items() if v}


def connect(pw: Pathway, f: Any, texts: Any) -> dict:
    """KEGG connect (job 21, kegg_link.py), here so run.py's one import line serves it; kegg_link imports this module."""
    from .kegg_link import connect as _connect
    return _connect(pw, f, texts)
