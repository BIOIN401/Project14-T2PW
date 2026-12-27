"""Orient database steps (job 44, ERRORS.md D8): a step the paper does not state runs the way the cell runs it.

A KEGG map is undirected: the frame writes each reaction in the order of KEGG's EQUATION, which is arbitrary for a reversible one
(R02391 reads bilirubin + NAD+ -> biliverdin + NADH, the cell makes bilirubin from biliverdin). The map's KGML draws an arrow for each
reaction (substrate -> product, ``irreversible``), which is the physiological direction. Order of evidence:
1. the paper wins: a step with any paper or common_sense evidence is never turned;
2. the route: a step whose substrate a solid step makes, or whose product a solid step uses, keeps its direction (the chain was built on it);
   one that only fits the chain turned round is turned. Not a step whose direction only KEGG's writing gave (run["weak_direction"]): the
   route never keeps it against 3 or 4;
3. KEGG's map arrow (every irreversible arrow of the reactions that share the step's EC says the other way, none says the same way);
4. KEGG's modules of the step's map, where every module that lists the reaction runs it one way: they speak where no irreversible arrow
   does (job 68: fatty acid elongation) and outrank arrows that say the opposite (job 78: sulfite reductase).
A search loop step's note names no map (job 172, A167): its arrows are those of the maps its reaction's KEGG record lists, and a reaction that any of
them draws both ways has none (rule 4 is silent: no module is the step's own). Written as KEGG's EQUATION writes it, only KEGG's writing gave its direction.
A side made of currency alone (ammonia, CO2) is read with all its compounds (job 78: nitrite reductase). When the main compounds match no
arrow, both sides are read with every compound but water and H+ (job 139: ribonucleotide reductase, thioredoxin beside ADP).
A turned step swaps its inputs and outputs whole, so the cofactors go with it (NAD+ and NADH). Nothing is deleted, and a turn never makes a step
solid (job 58: kegg_solid.py decides that). run["orient"] lists every step. ``one_way``, which run.py calls once the steps have their places
and no later lookup adds one, then keeps one of two solid steps that mirror each other (job 78).
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

from ..llm.agent_ground import LOOP
from ..lookup.http import FetchError
from ..lookup.kegg_hold import NEVER_SOLID, REVERSED, unchemical
from ..lookup.kegg_split import GUARD
from ..lookup.kegg_parse import _get, entries, equation, parse_flat, parse_module
from ..lookup.kegg_solid import _kegg_ids, hub_ids

RID = re.compile(r"R\d{5}")
MAPNOTE = re.compile(r"KEGG map map(\d{5})")
EC_OF = re.compile(r"reaction (R\d{5}), EC ([\d.\-]+(?: [\d.\-]+)*)")
OWN_MAP = re.compile(r"\brn(?!011)(\d{5})\b")  # a map a reaction's record lists; 011xx are the global maps, drawn nearly all both ways


def parse_kgml(text: str, out: dict) -> dict:
    """Add the reactions of one KGML file to ``out``: {reaction: [(type, substrates, products)]} (KEGG compound ids)."""
    for m in re.finditer(r'<reaction [^>]*?name="([^"]*)" type="([^"]*)">(.*?)</reaction>', text, re.S):
        side = {k: {x.split(":", 1)[-1] for kind, x in re.findall(r'<(substrate|product) id="\d+" name="([^"]*)"', m[3]) if kind == k}
                for k in ("substrate", "product")}
        for rid in m[1].replace("rn:", "").split():
            out.setdefault(rid, []).append((m[2], side["substrate"], side["product"]))
    return out


def arrows(f: Any, maps: set[str], pw: Any = None) -> dict[str, list[tuple[str, set[str], set[str]]]]:
    """The KGML arrows of the reference maps (rn00860; the plain map00860 file is empty). A map KEGG will not serve is skipped."""
    out: dict[str, list[tuple[str, set[str], set[str]]]] = {}
    for mp in sorted(maps):
        try:
            parse_kgml(_get(f, f"get/rn{mp}/kgml"), out)
        except FetchError as e:
            if pw is not None:
                pw.note("pathway", "warn", f"Orient: KEGG could not be reached for map {mp} ({e}), so its steps were not turned.")
    return out


def module_lines(f: Any, maps: set[str], pw: Any = None) -> dict[str, list[tuple[list[str], list[str], list[str]]]]:
    """{map number: the (reactions, from, to) lines of every KEGG module on that map}. A map whose modules KEGG will not serve is skipped."""
    out: dict[str, list[tuple[list[str], list[str], list[str]]]] = {}
    for mp in sorted(maps):
        try:
            ids = re.findall(r"md:(M\d{5})", _get(f, f"link/module/map{mp}"))
            out[mp] = [line for m in ids for line in parse_module(_get(f, "get/" + m))[0]]
        except FetchError as e:
            if pw is not None:
                pw.note("pathway", "warn", f"Orient: KEGG could not be reached for the modules of map {mp} ({e}), so they turned no step.")
    return out


def _own(pw: Any, f: Any, r: Any, rids: Any) -> tuple[dict, bool]:
    """(the one-way arrows of every map the records of ``rids`` list, whether the step runs as KEGG writes those reactions). A reaction
    KEGG does not answer for costs this step only: it gets no arrow."""
    ki, written, maps, out = _kegg_ids(pw, r.inputs)[1], True, set(), {}
    try:
        for rid in sorted(rids):
            text = _get(f, "get/rn:" + rid)
            maps |= set(OWN_MAP.findall(text))
            written &= ki <= {c for e in parse_flat(text) for c, _ in equation(" ".join(e.get("EQUATION", [])))[0]}
        for mp in sorted(maps):  # every map or none: a map not read could be the one that draws it both ways
            parse_kgml(_get(f, f"get/rn{mp}/kgml"), out)
    except FetchError as e:
        pw.note("pathway", "warn", f"Orient: KEGG could not be reached ({e}), so step {r.id} was not turned.")
        return {}, False
    return {x: v for x, v in out.items() if x in rids and all(kind == "irreversible" for kind, _, _ in v)}, written


def _cites(r: Any) -> dict[str, set[str]]:
    """{reaction id: its EC numbers} the step's KEGG evidence names."""
    ecs: dict[str, set[str]] = {}
    for e in r.evidence:
        if e.db == "KEGG" and e.accession and RID.fullmatch(e.accession):
            ecs.setdefault(e.accession, set())
            for rid, ec in EC_OF.findall(e.note or ""):
                ecs.setdefault(rid, set()).update(ec.split())
    return ecs


def _say(ki: set, ko: set, sub: set, prod: set) -> set[str]:
    """{"same"}, {"opposite"} or nothing: how a KEGG line sub -> prod reads against a step ki -> ko."""
    same, opp = bool(ki & sub) and bool(ko & prod), bool(ki & prod) and bool(ko & sub)
    return set() if same == opp else {"same" if same else "opposite"}


def _ends(pw: Any, parts: Any) -> set[str]:
    """KEGG ids a side is judged on: its main compounds, or all of them when it holds only currency."""
    return _kegg_ids(pw, parts)[1] or {c.kegg for p in parts if (c := pw.compound(p.ref)) and c.kegg}


def _verdict(pw: Any, r: Any, arrow: dict, ecs: dict[str, set[str]], lines: dict) -> tuple[str, set[str], str]:
    """("opposite" | "same" | "", the compounds KEGG draws for those reactions, who said it): what the irreversible arrows of the reactions
    that share the step's EC say about its direction, overruled by the modules of the step's maps where those all say otherwise or the
    arrows say nothing. The route is judged on the drawn pair only (R00648 draws methionine and its keto acid; the
    ammonia and peroxide the run lists are in every other step)."""
    mine = set(r.ec) | {x for pid in r.enzymes if (p := pw.protein(pid)) is not None for x in p.ec}
    ki, ko = _ends(pw, r.inputs), _ends(pw, r.outputs)
    say, drawn, mods = set(), set(), set()
    own = {rid for rid, ec in ecs.items() if not (mine and ec) or mine & ec}  # R02394 (EC 1.3.3.5, oxygen) is not the NAD step the run has (EC 1.3.1.24)
    every = tuple({c.kegg for p in s if (c := pw.compound(p.ref)) and c.kegg} - {"C00001", "C00080"} for s in (r.inputs, r.outputs))
    for a, b in ((ki, ko), every):  # job 139: a carrier protein hides the drawn pair (thioredoxin beside ADP), so then all but water and H+ are read
        if say:
            break
        for rid in own:
            for kind, sub, prod in arrow.get(rid, []):
                if kind == "irreversible" and a and b:
                    drawn |= sub | prod
                    say |= _say(a, b, sub, prod)
    who, listed = "KEGG's map arrow (KGML) runs", set()
    main = _kegg_ids(pw, r.inputs)[1] and _kegg_ids(pw, r.outputs)[1]  # modules list main compounds: they cannot speak for a currency side
    for mp in {m for e in r.evidence for m in MAPNOTE.findall(e.note or "")}:
        for rns, frm, to in lines.get(mp, []):
            if main and own & set(rns):
                listed |= set(frm) | set(to)
                mods |= _say(ki, ko, set(frm), set(to))
    if not say or (len(say) == len(mods) == 1 and say != mods):
        say, drawn, who = mods, drawn | listed, "the KEGG modules of its map run"
    return (say.pop() if len(say) == 1 else ""), drawn, who


def _unchemical(pw: Any, r: Any) -> bool:
    """Turning would make water a product of an EC 3 hydrolase, or oxygen a product of an EC 1.x.3 oxidase or an EC 1.13 / 1.14 oxygenase (KGML draws R00648 and R00657
    in the salvage direction; every one of these enzymes eats O2): the arrow is a map's, the enzyme class is the reaction's. The step's outputs after the turn are its inputs now."""
    ecs = set(r.ec) | {x for pid in r.enzymes if (p := pw.protein(pid)) is not None for x in p.ec}
    new = {c.kegg for p in r.inputs if (c := pw.compound(p.ref)) is not None}
    return unchemical(new, ecs)


def _blocked(pw: Any, r: Any, ecs: dict[str, set[str]], lines: dict) -> bool:
    """The chemistry guard. It yields to KEGG's own modules for a hydrolysis with one listed product (job 112, A94): mostly a ring opening, and the
    cell closes the ring with the same enzyme (R01127, R01993). One with two listed products keeps the guard: M00135 also lists a deacetylation backwards."""
    return _unchemical(pw, r) and not (len(r.outputs) == 1 and _verdict(pw, r, {}, ecs, lines)[0] == "opposite")


def _plain(e: Any) -> bool:
    """A KEGG reaction the frame (map or module) or the search loop cited, with no doubt written on it. The steps `connect` and
    `split` added possible on purpose (direction against the pathway's, no gene, middle compound unnamed) say "only possible"."""
    return (e.kind == "db" and e.db == "KEGG" and bool(e.accession) and (e.note or "").startswith(("KEGG map", "KEGG module", "from KEGG", "KEGG reaction"))
            and "only possible" not in (e.note or ""))


def _keep(status: str, left: set, right: set, made: set, eaten: set, s_made: set, s_eaten: set) -> tuple[bool, bool]:
    """(keep the direction, the route asks for the turn). A possible step keeps it when the route fits it as it is and not turned. A solid step
    is turned only when the paper's own (stated) steps ask for it and nothing fits it as it is."""
    fits_now, fits_turned = bool(left & made or right & eaten), bool(right & made or left & eaten)
    if status != "possible":
        fits_turned = bool(right & s_made or left & s_eaten)
        return fits_now or not fits_turned, fits_turned
    return fits_now and not fits_turned, fits_turned


def one_way(pw: Any) -> None:
    """Job 78 (ERRORS.md A50 a): two solid steps that are each other's mirror in every molecule but water and H+, not in two different
    places, are one reaction. One database step is made `possible`: the one orient kept against KEGG's direction (only its mirror held it),
    else the later one. Never one KEGG agrees with (a paper reading of NADase run backwards must not dash it), and two steps of the paper
    both stay. Records run["orient"]["mirrored"]."""
    o = pw.run.setdefault("orient", {})
    against, agreed = o.get("kept_by_route", []) + o.get("kept_by_chemistry", []), o.get("agreed", [])
    def side(parts: Any) -> frozenset:
        return frozenset(c.kegg or c.id for p in parts if (c := pw.compound(p.ref)) and c.kegg not in ("C00001", "C00080")
                         and c.name.casefold() not in ("water", "h2o", "h+", "proton", "hydron", "hydrogen ion"))
    out = o["mirrored"] = []
    solid = [r for r in pw.reactions if r.status != "possible"]
    for i, a in enumerate(solid):
        for b in solid[i + 1:]:
            x, y = side(a.inputs), side(a.outputs)
            if "possible" in (a.status, b.status) or not (x and y) or (side(b.outputs), side(b.inputs)) != (x, y) or (a.place and b.place and a.place != b.place):
                continue
            if not (database := [s for s in (a, b) if s.status == "filled" and s.id not in agreed and all(e.kind == "db" for e in s.evidence)]):
                continue
            drop = max(database, key=lambda s: (s.id in against, s is b))
            drop.status = "possible"
            pw.note(drop.id, "info", f"This is step {(a if drop is b else b).id} written the other way round, so it is only possible: one reaction is one step.")
            out.append(drop.id)


def _drawn(kgml: dict, rids: Any) -> set[str]:
    """The compounds (or glycans) the parsed KGML draws for the reactions ``rids``."""
    return {c for rid in rids for _, sub, prod in kgml.get(rid, []) for x in sub | prod for c in re.findall(r"[CG]\d{5}", x)}


def _twins(mine: dict[str, list[str]], theirs: list[dict]) -> set[str]:
    """Of ``mine`` {KEGG id: names}, the ids that carry a name one of the drawn entries carries too: one molecule under two ids."""
    drawn = {n.strip().rstrip(";").casefold() for e in theirs for n in e.get("NAME", [])}
    return {k for k, names in mine.items() if drawn & {n.casefold() for n in names}}


def map_drawn(pw: Any, f: Any) -> dict[str, list[str]]:
    """{step id: the compounds KEGG's own map draws for its reactions}, for the drawing (job 253): the map the step's note names, else those
    its reaction's record lists. A step whose map does not draw it has no entry: nothing is known. A participant under another id that names
    a drawn compound counts as drawn (job 259). The first lookup KEGG does not answer ends it: what is known is kept."""
    out, kgml, mine = {}, {}, {}
    try:
        for r in pw.reactions:
            rids, maps = _cites(r), {m for e in r.evidence for m in MAPNOTE.findall(e.note or "")}
            for rid in () if maps else rids:
                maps |= set(OWN_MAP.findall(_get(f, "get/rn:" + rid)))
            ids: set = set()
            for mp in maps if rids else ():
                if mp not in kgml:
                    one: dict = {}
                    parse_kgml(_get(f, f"get/rn{mp}/kgml"), one)
                    kgml[mp] = one
                ids |= _drawn(kgml[mp], rids)
            if ids:
                out[r.id] = sorted(ids)
                mine[r.id] = {c.kegg: [c.name, *c.synonyms] for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) and c.kegg and c.kegg not in ids}
        ask = sorted({x for rid, m in mine.items() if m for x in out[rid]})
        named = entries(f, "cpd", ask)
        for rid, m in mine.items():
            out[rid] = sorted(set(out[rid]) | _twins(m, [named[x] for x in out[rid] if x in named]))
    except FetchError as e:
        pw.note("pathway", "warn", f"Drawing data: KEGG could not be reached ({e}), so some molecules stay big.")
    return out


def orient(pw: Any, f: Any) -> dict:
    """Turn the database steps that run against KEGG's direction and against the route, then read what KEGG's maps draw."""
    out = _turn(pw, f)
    pw.run["map_drawn"] = map_drawn(pw, f)
    return out


def _turn(pw: Any, f: Any) -> dict:
    """The turning half of orient. Records run["orient"]."""
    out: dict = {"turned": [], "kept_by_route": [], "kept_by_chemistry": [], "agreed": []}
    pw.run["orient"] = out
    cand = {}
    for r in pw.reactions:
        ecs, ev = _cites(r), r.evidence
        if ecs and not (ecs.keys() & (NEVER_SOLID.keys() | REVERSED.keys())) and ev and all(e.kind == "db" for e in ev) \
                and not any("only possible" in (e.note or "") for e in ev) and any(_plain(e) for e in ev):
            cand[r.id] = ecs
    maps = {m for r in pw.reactions if r.id in cand for e in r.evidence for m in MAPNOTE.findall(e.note or "")}
    if not cand:
        return out
    arrow, lines = arrows(f, maps, pw), module_lines(f, maps, pw)
    weak = set(pw.run.get("weak_direction", []))
    solid = [x for x in pw.reactions if x.status != "possible"]  # built once: orient promotes nothing, so this stays as the pass began
    skip = GUARD | hub_ids(pw)  # hubs and job 41's GUARD decide nothing
    chain = lambda xs: ({k for x in xs for k in _kegg_ids(pw, x.outputs)[1]} - skip, {k for x in xs for k in _kegg_ids(pw, x.inputs)[1]} - skip)  # noqa: E731
    base = [x for x in solid if x.id not in weak]
    for r in [x for x in pw.reactions if x.id in cand]:
        own, written, notes = arrow, r.id in weak, [e.note or "" for e in r.evidence]
        if any(LOOP in n for n in notes) and not any(MAPNOTE.search(n) for n in notes):
            own, written = _own(pw, f, r, cand[r.id])
        verdict, drawn, who = _verdict(pw, r, own, cand[r.id], lines)
        if verdict != "opposite":
            out["agreed"] += [r.id] if verdict else []
            continue
        made, eaten = chain([x for x in base if x.id != r.id])  # the step itself is no support for itself
        s_made, s_eaten = chain([x for x in base if x.id != r.id and x.status == "stated"])  # only the paper's own steps ask a solid step to turn
        left, right = _ends(pw, r.inputs) & drawn - skip, _ends(pw, r.outputs) & drawn - skip
        if _blocked(pw, r, cand[r.id], lines):
            out["kept_by_chemistry"].append(r.id)
            continue
        keep, fits_turned = _keep("possible" if written else r.status, left, right, made, eaten, s_made, s_eaten)
        if keep and not written:  # job 119: the route vouches for no direction that only KEGG's writing gave
            out["kept_by_route"].append(r.id)  # the route outranks the map arrow; a solid step is turned only when a stated step asks for it alone
            continue
        names = lambda parts: " + ".join(c.name for p in parts if (c := pw.compound(p.ref)))  # noqa: E731
        was = f"{names(r.inputs)} -> {names(r.outputs)}"
        why = who + " the other way" + ("; the route agrees (a solid step makes its new substrate or uses its new product)" if fits_turned else "")
        r.inputs, r.outputs = r.outputs, r.inputs
        r.evidence = [dataclasses.replace(e, note=(e.note or "") + "; direction turned: " + why) if e.accession in cand[r.id] else e for e in r.evidence]
        pw.note(r.id, "info", f"Direction turned ({why}); it was written {was}.")
        out["turned"].append(r.id)
    return out
