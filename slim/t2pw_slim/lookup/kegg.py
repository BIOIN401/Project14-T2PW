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

from ..build.merge import Merger, _add_ev, name_key
from ..build.name_join import pairs
from ..inputs.target import target_of
from ..llm.schema import Enzyme, Part, Step
from ..llm.second_look import _norm
from ..model import Evidence, Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg_cpd import also_named, between as between_modules, ortho_steps, other_isomer, with_subject
from .kegg_hold import NEVER_SOLID, REVERSED, unchemical
from .kegg_solid import own_map, same_kind, same_way
from .kegg_parse import BASE, BATCH, _get, _q, entries, equation, parse_flat, parse_module, search  # noqa: F401
from .kegg_look import acceptor_dropped, already_made, ec_of, main_ones, look_up_added, keep_ecs, locate, one_equation, reverse_of, reviewed, say_down, taxon_backs, unlabelled  # noqa: F401  (moved out to keep this file under 400 lines)

MAX_STEPS = 40  # reactions of one module
MAP_CAP = 25    # reactions taken from a map (they are only possible steps)
MAX_GENES = 3   # genes listed per EC number


def _t(s: str) -> str:
    return re.sub(r"^(l|d|dl) ", "", _norm(s))


def modules(rows: list[list[str]], name: str):
    """The modules whose name is about the target, in KEGG's order: a biosynthesis name needs a module that makes it (its
    product is the target), a degradation name one that starts from it, any other name either, but by its product only a
    biosynthesis module (job 79: "Histidine degradation ... => glutamate" is not glutamate metabolism). A module whose name
    says neither (M00047 "Creatine pathway") also fits a biosynthesis or degradation name when its subject is the target."""
    target = _t(target_of(name))
    bio, deg = re.search(r"(?i)synthesis|anabolism", name), re.search(r"(?i)degradation|catabolism", name)
    later = []  # job 27: "Gibberellin A12 biosynthesis, plants, GAPP => GA12" is the biosynthesis of its subject, though the
    for mid, mname in rows:  # product is written "GA12": taken after every module that fits as before, so no earlier pick changes
        parts = [p.strip() for p in mname.split("=>")]
        subj = _t(re.sub(r"(?i)\b(biosynthesis|synthesis|degradation|catabolism|pathway|cycle)\b", " ", parts[0].split(",")[0]))
        made, uses = len(parts) > 1 and _t(parts[-1]) == target and "biosynthesis" in mname.lower(), subj == target
        kind_ok = ("biosynthesis" in mname.lower()) if bio else ("degradation" in mname.lower()) if deg else True
        plain = (bio or deg) and not re.search(r"(?i)synthesis|degradation|catabolism|anabolism", mname)
        if (kind_ok and ((uses if deg else made) or (not bio and not deg and (made or uses)))) or (plain and uses):
            yield mid, mname
        elif bio and uses and kind_ok:
            later.append((mid, mname))
    yield from later


def pick_map(pw: Pathway, maps: list[list[str]], target: str) -> list[list[str]]:
    """The candidate maps, best first: the pathway's exact name, then its own by main words (job 60), then a title that holds the target."""
    fit = [m for m in maps if own_map(pw, m[1]) or f" {_t(target)} " in f" {_t(m[1])} "]
    return sorted(fit, key=lambda m: (_t(m[1]) != _t(pw.name), not own_map(pw, m[1])))


def read_map(maps: list[list[str]], text_of: Any) -> tuple[Optional[list[str]], list[str]]:
    """(map, its reaction ids) of the first candidate that lists a reaction (job 67): a signalling map with none is never the pick."""
    return next(((m, ids) for m in maps if (ids := list(dict.fromkeys(re.findall(r"R\d{5}", text_of(m[0])))))), (None, []))


def word_maps(name: str, maps: list[list[str]], target: str) -> list[list[str]]:
    """Job 67: the maps whose title holds every main word of a two-or-more-word target, in any order; those of the name's kind first."""
    words = lambda s: set(re.findall(r"[a-z0-9]+", s.casefold())) - {"and", "of", "the", "l", "d", "dl"}  # noqa: E731
    want = words(target)
    fit = [m for m in maps if len(want) > 1 and want <= words(m[1])]
    return sorted(fit, key=lambda m: not same_kind(name, m[1]))


def other_names(text: str, name: str, target: str) -> list[tuple[str, str]]:
    """Job 67: from KEGG find/compound text, (the pathway name, the target) under every other name of a compound that carries the
    target exactly ("citric acid": "citrate"). Only those names are searched for, never the maps the compound is in."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        names = [n.strip().casefold() for n in line.partition("\t")[2].split(";")]
        for syn in names if target in names else []:
            alias = re.sub(re.escape(target), lambda _: syn, name, flags=re.I)
            if syn != target and alias != name and sum(c.isalpha() for c in syn) >= 4:
                out[syn] = alias
    return [(alias, syn) for syn, alias in out.items()]


def own_alias(names: list[tuple[str, str]], title: str) -> bool:
    """Is the map own (job 60's rule) under one of the other names? A bracketed gloss is not read: "Citrate cycle (TCA cycle)"."""
    bare = re.sub(r"\s*\([^)]*\)", "", title)
    return any(own_map(Pathway(name=n, organism=""), bare) for n, _ in names)


def module_ecs(f: Any, mid: str) -> list[str]:
    route, _ = parse_module(_get(f, "get/" + mid))
    rn = entries(f, "rn", [x for r in route[:MAX_STEPS] for x in r[0]])
    return list(dict.fromkeys(x for v in rn.values() for ln in v.get("ENZYME", []) for x in ln.split()))


def organism_code(f: Any, organism: str) -> Optional[str]:
    """KEGG organism code through find/genome (list/organism answers HTTP 400 today): the exact species name, else for a name
    of two or more words the first strain listed (Escherichia coli gives eco, the K-12 reference). A single word never matches
    by its start: "Onion yellows phytoplasma" is no onion."""
    want, first = organism.casefold().strip(), None
    for line in _get(f, "find/genome/" + _q(organism)).splitlines():
        code, _, nm = line.partition("\t")[2].partition("; ")
        if code and nm.split(" (")[0].casefold() == want:
            return code
        if code and first is None and " " in want and nm.casefold().startswith(want + " "):
            first = code
    return first


def genes(f: Any, code: str, ecs: list[str], taxon: Any = None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for i in range(0, len(ecs), BATCH):
        for line in _get(f, f"link/{code}/" + "+".join("ec:" + e for e in ecs[i:i + BATCH])).splitlines():
            ec, _, g = line.partition("\t")
            if g and len(out.setdefault(ec[3:], [])) < MAX_GENES:
                out[ec[3:]].append(g.split(":", 1)[-1])
    return {**out, **reviewed(f, taxon, [e for e in ecs if not out.get(e)])}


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
            if out.get("kind") == "module" and not between:
                try:  # job 72: the other modules of the same name (NAD from tryptophan as well as from aspartate)
                    for more in also_named(pw, f, target, out):
                        _frame(pw, f, target, given=more)
                except FetchError as e:
                    pw.note("pathway", "warn", f"KEGG modules: KEGG could not be reached ({e}); the first module's steps stay.")
                pw.run["kegg"] = out  # the module the run is named after stays the first one
                try:  # job 29: the map's other reactions chain to the module's steps
                    _frame(pw, f, target, use_map=True, other=out.get("search"))
                except FetchError as e:
                    pw.note("pathway", "warn", f"KEGG map: KEGG could not be reached ({e}); the module's steps stay, no map step was taken.")
            return out
        return between_modules(pw, f, target)  # job 23: the name gave no usable module
    except FetchError as e:
        pw.run["kegg_error"] = str(e)  # job 71: an outage is not "no such name"
        pw.note("pathway", "warn", f"KEGG frame: KEGG could not be reached ({e}), so no step was taken from it.")
        return {}


def _frame(pw: Pathway, f: Any, target: str, between: bool = False, given: Any = None, use_map: bool = False,
           other: Any = None, loose: bool = False, skip: Any = ()) -> Optional[dict]:
    """given: a module (id, name, our compounds it holds) found from the pathway's compounds, used instead of the name search.
    None: between, and the name gave no usable module. use_map (job 29): the map even when a module was found.
    other (job 67): the (name, target) pairs to search under KEGG's other names, when the name itself gave nothing.
    loose (job 71): they are a model's names: a module that runs the name's way, never a map; a step needs an organism gene."""
    extra = bool(given and not given[2])  # job 72: a further module of the pathway's name
    code = organism_code(f, pw.organism) if pw.organism else None
    if not code:
        pw.note("pathway", "info", f'KEGG frame: no KEGG organism code for "{pw.organism}", so no genes are listed.')
    terms = other or [(pw.name, target)]
    named = () if use_map else ((m, n, None) for name, t in terms for m, n in modules(search(f, "module", t), name) if not loose or (same_way(pw.name, n) and m not in skip))
    mod = None
    # job 23: the skipped-step check, when the name finds no usable module, tries the modules that hold two of our compounds
    for cand in with_subject(pw, f, [given] if given else named, between):
        if not between and other_isomer(f, pw.name, "get/" + cand[0]):  # job 102: gaps between our own steps cannot be another isomer's
            pw.note("pathway", "info", f"KEGG frame: module {cand[0]} ({cand[1]}) was skipped: it is about another stereoisomer than the name writes.")
            continue
        if code and (ecs := module_ecs(f, cand[0])) and not genes(f, code, ecs):  # job 18: no gene in the organism: skipped
            pw.note("pathway", "info", f"KEGG frame: module {cand[0]} ({cand[1]}) was skipped: {code} has no gene for any of its steps.")
            continue
        mod = cand[:2]
        break
    enz_names: dict[str, str] = {}
    if mod:
        route, enz_names = parse_module(_get(f, "get/" + mod[0]))
        route = route[:MAX_STEPS]
        if extra:  # job 72: a module's first ortholog name may be another clade's ("actinobacteria type"): the EC names it
            enz_names = {}
    elif between:  # a map is undirected, so it cannot say what lies between two steps
        return {} if given else None
    else:
        # job 69: under another name only the pathway's own map, never a title that merely holds it
        maps = [m for _, t in other for m in search(f, "pathway", t) if not loose and own_alias(other, m[1])] if other else pick_map(pw, search(f, "pathway", target), target)
        no = "KEGG frame: map {} was skipped: it is about another stereoisomer than the name writes."
        links = lambda m: pw.note("pathway", "info", no.format(m)) or "" if other_isomer(f, pw.name, f"link/cpd/{m}") else _get(f, f"link/rn/{m}")  # noqa: E731
        mod, ids = read_map(maps, links)
        own = bool(mod and other)
        if not mod and not use_map and not other:  # job 67: the words in another order ("glycine and serine": "Glycine, serine and threonine metabolism")
            every = [ln.split("\t") for ln in _get(f, "list/pathway").splitlines() if "\t" in ln]
            mod, ids = read_map(word_maps(pw.name, every, target), links)
            own = bool(mod) and same_kind(pw.name, mod[1])
        if own:
            pw.run.setdefault("kegg_own", []).append(mod[1])
        route = [([x], [], []) for x in ids]  # job 29: the whole map; the organism check below picks the steps
    if not mod or not route:  # job 67: the last try, KEGG's other names for the target compound
        if not (other or use_map or between) and (alt := other_names(_get(f, "find/compound/" + _q(target)), pw.name, target)):
            return _frame(pw, f, target, other=alt)
        pw.note("pathway", "info", f'KEGG frame: took no module or map with reactions from KEGG for "{target}".')
        return {}
    mid, mname = mod
    if other and not use_map:
        pw.note("pathway", "info", f'KEGG frame: nothing is named for "{target}", so other names were searched ({", ".join(n for n, _ in other)}): {mid} ({mname}).')
    is_module = mid.startswith("M")
    rn = entries(f, "rn", [x for r in route for x in r[0]])
    eqs = {k: equation(" ".join(v.get("EQUATION", []))) for k, v in rn.items()}
    ecs = list(dict.fromkeys(x for v in rn.values() for ln in v.get("ENZYME", []) for x in ln.split()))
    gene = genes(f, code, ecs, pw.taxon) if code and ecs else {}
    say_down(pw, f)
    # job 29: a map reaction can be solid only with a gene in the organism for one of its ECs; one with no EC is possible
    ok = {k for k, v in rn.items() if any(gene.get(x) for ln in v.get("ENZYME", []) for x in ln.split())} if code else set()
    ok -= NEVER_SOLID.keys()  # job 36: R00220 is never solid
    if not is_module:  # the reactions that pass, then the first MAP_CAP of the others (only possible)
        rest = [r for r in route if r[0][0] not in ok]
        route = [r for r in route if r[0][0] in ok] + rest[:MAP_CAP]
        if len(rest) > MAP_CAP:
            pw.note("pathway", "info", f"KEGG map {mid}: {len(rest) - MAP_CAP} more reactions with no gene or no EC number in the organism "
                    f"were not taken (the first {MAP_CAP} were, as possible steps).")
    cids = sorted({c for r in route for x in r[0] if x in eqs for side in eqs[x] for c, _ in side} | {c for r in route for c in r[1] + r[2]})
    names: dict[str, list[str]] = {}
    for pre, grp in (("cpd", [c for c in cids if c[0] == "C"]), ("gl", [c for c in cids if c[0] == "G"])):
        for cid, e in entries(f, pre, grp).items():
            names[cid] = [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()]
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
    def back_ok(r, rns):  # job 27: a step of ours written the other way round is this map reaction run backwards when their
        # ECs share one; with no EC on one side, when every molecule of ours is in KEGG's equation (R03036 has H2O and AMP, PPAT ATP)
        ours = ec_of(pw, r)
        theirs = {x for y in rns if y in rn for ln in rn[y].get("ENZYME", []) for x in ln.split()}
        if ours and theirs:
            return bool(ours & theirs)
        kc = {k.id for y in rns if y in eqs for side in eqs[y] for c, _ in side if (k := known(c)) is not None}
        return {p.ref for p in r.inputs + r.outputs} <= kc

    def find(frm: list[str], to: list[str], rns: Any = ()):  # the pathway's own step for this route step, by its main compounds
        a, b = ({c.id for c in cs} if (cs := [known(x) for x in xs]) and None not in cs else None for xs in (frm, to))
        return a, b, next((r for r in pw.reactions if a and b and (
            (a <= {p.ref for p in r.inputs} and b <= {p.ref for p in r.outputs}) or
            (not is_module and a <= {p.ref for p in r.outputs} and b <= {p.ref for p in r.inputs} and back_ok(r, rns)))), None)
    # job 23, between check: a step whose orthologs the organism has no gene for (by KO, not EC) cannot anchor or be added
    og = ortho_steps(f, code, mid) if is_module and code else {}
    nogene = lambda rns: bool(og) and all(og.get(r) is False for r in rns)  # noqa: E731
    hit, lumps = locate(pw, [(None, None) if nogene(r) else find(x, y)[:2] for r, x, y in route], f) if between else (set(), {})
    anchors = hit | {i for span in lumps.values() for i in span}
    if between and len(anchors) < 2:
        if given:  # a module found from our compounds that matches fewer than 2 steps is no news
            return {}
        pw.run["kegg_between"] = [{"id": mid, "name": mname, "matched": len(anchors), "added": 0}]
        pw.note("pathway", "info", f"KEGG check: module {mid} ({mname}) has {len(route)} steps, but {len(anchors)} could be "
                "matched to this pathway's steps (by KEGG compound id, then by name), so no skipped step was looked for.")
        return {}
    if given and given[2]:  # found from our compounds; a module of the same name (job 72) lists none
        pw.note("pathway", "info", f"KEGG check: no usable KEGG module is named for \"{target}\"; module {mid} ({mname}) was found "
                f"from the pathway's compounds, not from its name: it holds {', '.join(given[2])}.")
    lo, hi, put = min(anchors, default=0), max(anchors, default=0), []
    for i, (rns, frm, to) in enumerate(route):
        _, made, old = find(frm, to, rns)
        # a step that already makes this product is the same step under other names: no near-duplicate (job 14), unless
        # the step is the one of ours that lumps this part of the route
        lumper = {rid for rid, (a, b) in lumps.items() if a <= i <= b}
        if dup := old is None and already_made(pw.reactions, made, lumper, extra):  # job 164: never skipped without a word
            pw.note("pathway", "info", f"KEGG frame: reaction {rns[0]} of {mid} was not added: step {dup.id} already makes its product.")
        if dup or (between and (old is not None or not lo <= i <= hi or nogene(rns))):
            continue  # first, so the check emits none of the frame's per-step notes for a step it never adds
        rid = next((x for x in rns if x in rn), None)
        if rid is None:
            pw.note("pathway", "info", f"KEGG frame: reaction {rns[0]} could not be read from KEGG and was skipped.")
            continue
        sides = []
        for x in (y for y in rns if y in rn):
            lf, rt = eqs[x]
            if x in REVERSED:  # job 36: R02287 runs the biosynthetic way (kegg_hold.py)
                lf, rt = rt, lf
            if is_module and set(to) & {c for c, _ in lf} and not set(frm) & {c for c, _ in lf}:
                lf, rt = rt, lf  # KEGG writes the equation either way round; the module gives the direction
            sides.append((lf, rt))
        (left, right), cut = sides[0], False
        if len(sides) > 1:  # alternatives (R00985,R00986; R04429,R04430)
            cur = lambda c: is_currency((names.get(c) or [""])[0], kegg=c)  # noqa: E731
            pick, left, right = one_equation([y for y in rns if y in rn], sides, cur, main_ones(f, rn, [y for y in rns if y in rn], ok))
            rid, cut = pick or rid, acceptor_dropped(sides, left, right, cur)
            pw.note("pathway", "info", f"KEGG frame: {', '.join(rns)} are alternatives for one step of {mid}; " + (
                f"they differ only in cofactors, so the equation of {pick} was taken (the first with an organism gene, else the first)."
                if pick else "only the molecules they share were kept, and Rhea may add the rest."))
        main = lambda xs: [c for c, _ in xs if names.get(c) and not is_currency(names[c][0])] or [c for c, _ in xs]  # noqa: E731
        frm, to = (frm, to) if is_module else (main(left), main(right))
        left, right = (sorted(x, key=lambda t: t[0] not in frm + to) for x in (left, right))  # the chain's molecule first
        old = find(frm, to, rns)[2]
        ec = list(dict.fromkeys(x for y in [rid, *rns] if y in rn for ln in rn[y].get("ENZYME", []) for x in ln.split()))
        # a module step the organism has no gene for stays possible (job 18); no EC: nothing to check; no code: job 117, UniProt
        # the module's orthologs decide when it lists any for the step (job 23); outside the between check, only for a step with no complete EC (job 102, 423)
        orth = [og[x] for x in rns if x in og] if between or not any(re.fullmatch(r"\d+\.\d+\.\d+\.\d+", x) for x in ec) else []
        backed, unbacked = taxon_backs(pw, f, ec) if is_module and not code else (False, f"; {code} has no gene for it, so it is only possible")
        sure = (is_module and ((any(orth) if orth else not ec or any(gene.get(x) for x in ec)) if code else backed)) or (not is_module and rid in ok and own_map(pw, mname))
        sure = sure and (not loose or any(gene.get(x) for x in ec))  # job 71: under a model's name, no EC or no gene is possible
        why = f"KEGG {'module' if is_module else 'map'} {mid} ({mname}), reaction {rid}" + (f", EC {' '.join(ec)}" if ec else "")
        if is_module and (not sure or not code):
            why += unbacked
        if len(rns) > 1:
            why += f"; the {'module' if is_module else 'map'} also lists {', '.join(y for y in rns if y != rid)} for this step"
        if sure and not is_module:
            why = f"from {why}; the map is the pathway's own (by its title) and {code} has a gene for it, so every such reaction is taken in KEGG's written direction"
        if cut:
            sure, why = False, why + "; its alternatives share no acceptor, so what they share is not a whole step and is only possible"
        if rid in NEVER_SOLID:
            sure, why = False, why + "; " + NEVER_SOLID[rid]
        if rid in REVERSED:
            why += "; " + REVERSED[rid]
        if sure and not is_module and unchemical({c for c, _ in right}, set(ec)):  # job 56: written that way it would make O2 from an oxygenase or water from a hydrolase
            sure, why = False, why + "; written that way it makes oxygen or water against its enzyme class, so it is only possible"
        if (rv := reverse_of(pw, *find(frm, to, rns)[:2])) is not None and old is None:  # the paper states it the other way round
            sure = False
            why += f"; the paper states the reverse step {rv.id}, so this database step is only possible"
        for x in ec:
            if gene.get(x):
                why += f"; {code} genes for EC {x}: {', '.join(gene[x])}"
        ev = Evidence(kind="db", db="KEGG", accession=rid, note=why)
        one = lambda x: gene[x][0] if len(gene.get(x, [])) == 1 and ":" not in gene[x][0] and not gene[x][0].isdigit() else None  # noqa: E731  one locus only
        hide = unlabelled(pw, f, ec, gene)  # job 133: no label for an EC the organism does not have, beside one it has
        enz = [Enzyme(enz_names.get(rid) if i == 0 and enz_names.get(rid) else f"EC {x}", one(x), x) for i, x in enumerate(ec)
               if x not in hide or (i == 0 and enz_names.get(rid))] \
            or ([Enzyme(enz_names[rid])] if enz_names.get(rid) else [])
        if old is not None:  # the abstract has it: its place, enzyme and status stay
            _add_ev(old.evidence, ev)
            if old.ec and ec and not set(old.ec) & set(ec):
                pw.note(old.id, "info", f"KEGG reaction {rid} gives EC {' '.join(ec)}, the paper's step EC {' '.join(old.ec)}; the paper's step is kept.")
            for z in enz if not old.enzymes else []:
                p = m.protein(z.name, z.gene, z.ec, ev)
                old.enzymes.append(p.id)
                old.ec += [x for x in ec if x not in old.ec]
            joined += 1
            continue
        part = lambda xs: [Part(known(c).name if known(c) else (names.get(c) or [f"KEGG {c}"])[0], k) for c, k in xs]  # noqa: E731
        was = {c.id for c in pw.compounds}
        statuses = {r.id: r.status for r in pw.reactions}
        step = Step(kind="reaction", inputs=part(left), outputs=part(right), enzymes=enz, place=None,
                    from_place=None, to_place=None, cargo=[], reversible=None,
                    certainty="stated" if sure else "possible", quote="", scope="core")
        got = m.add_step(step, ev)
        keep_ecs(m, got, step, ev, ec, hide, got.id not in statuses)
        for r in pw.reactions:
            r.status = statuses.get(r.id, "filled" if sure else "possible")
            if r.id not in statuses and (sure and not is_module):
                pw.run.setdefault("weak_direction", []).append(r.id)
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
    out = {"id": mid, "name": mname, "kind": "module" if is_module else "map", "added": added, "joined": joined, "organism_code": code}
    if other:
        out["search"] = other
    if between:  # not pw.run["kegg"]: that key means the whole frame ran
        pw.run["kegg_between"] = [out]
        if added:
            pw.note("pathway", "info", f"KEGG check: {added} step(s) that lie between steps the paper gives, or that a paper "
                    f"step lumps, came from KEGG module {mid} ({mname}); the paper's own steps were not changed.")
        else:
            pw.note("pathway", "info", f"KEGG check: {len(anchors)} of the {len(route)} steps of module {mid} ({mname}) match "
                    "this pathway's steps, and none of the module's steps between them is missing.")
        return out
    pw.run["kegg_map" if use_map else "kegg"] = out
    why = ("A paper was read as its abstract only, " if any(p.text_source == "abstract_only" for p in pw.papers) else
           "No paper was read, " if not pw.papers else "The name was searched without a paper given, ")
    pw.note("pathway", "info", f"{why}so {added} step(s) came from KEGG {out['kind']} {mid} ({mname})"
            + (f"; {joined} more were already in the paper text and now cite KEGG too" if joined else "")
            + ("." if is_module else ". A map is undirected and broader than the route: its steps are filled only when the map is the pathway's own "
               "(by its title), the organism has a gene for the reaction and KEGG's direction stands; the others are only possible (dashed, not in the SBML)."))
    return out


def connect(pw: Pathway, f: Any, texts: Any) -> dict:
    """KEGG connect (job 21, kegg_link.py), here so run.py's one import line serves it; kegg_link imports this module."""
    from .kegg_link import connect as _connect
    return _connect(pw, f, texts)
