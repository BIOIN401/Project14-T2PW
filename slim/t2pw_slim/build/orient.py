"""Orient database steps (job 44, ERRORS.md D8): a step the paper does not state runs the way the cell runs it.

A KEGG map is undirected: the frame writes each reaction in the order of KEGG's EQUATION, which is arbitrary for a reversible one
(R02391 reads bilirubin + NAD+ -> biliverdin + NADH, the cell makes bilirubin from biliverdin). The map's KGML draws an arrow for each
reaction (substrate -> product, ``irreversible``), which is the physiological direction. Order of evidence:
1. the paper wins: a step with any paper or common_sense evidence is never turned;
2. the route: a step whose substrate a solid step makes, or whose product a solid step uses, keeps its direction (the chain was built on it);
   one that only fits the chain turned round is turned;
3. KEGG's map arrow (every irreversible arrow of the reactions that share the step's EC says the other way, none says the same way).
A turned step swaps its inputs and outputs whole, so the cofactors go with it (NAD+ and NADH). Nothing is deleted. A `possible` step that
the turn puts next to the chain on one side, with a gene in the organism, becomes `filled` with the rule of the frame's ``kegg_map.grow``
(it would have been taken had the frame known the direction). run["orient"] lists every step.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

from ..checks.shape import HUB
from ..lookup.http import FetchError
from ..lookup.kegg_hold import NEVER_SOLID, REVERSED
from ..lookup.kegg_onesided import GUARD
from ..lookup.kegg_parse import _get
from ..lookup.kegg_promote import _kegg_ids, _plain

RID = re.compile(r"R\d{5}")
MAPNOTE = re.compile(r"KEGG map map(\d{5})")
EC_OF = re.compile(r"reaction (R\d{5}), EC ([\d.\-]+(?: [\d.\-]+)*)")
GENES = re.compile(r"\b[a-z]{3,4} genes for EC")
WATER, OXYGEN = "C00001", "C00007"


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


def _cites(r: Any) -> dict[str, set[str]]:
    """{reaction id: its EC numbers} the step's KEGG evidence names."""
    ecs: dict[str, set[str]] = {}
    for e in r.evidence:
        if e.db == "KEGG" and e.accession and RID.fullmatch(e.accession):
            ecs.setdefault(e.accession, set())
            for rid, ec in EC_OF.findall(e.note or ""):
                ecs.setdefault(rid, set()).update(ec.split())
    return ecs


def _verdict(pw: Any, r: Any, arrow: dict, ecs: dict[str, set[str]]) -> tuple[str, set[str]]:
    """("opposite" | "same" | "", the compounds KGML draws for those reactions): what the irreversible arrows of the reactions that share
    the step's EC say about its direction. The route is judged on the drawn pair only (R00648 draws methionine and its keto acid; the
    ammonia and peroxide the run lists are in every other step)."""
    mine = set(r.ec) | {x for pid in r.enzymes if (p := pw.protein(pid)) is not None for x in p.ec}
    ki, ko = _kegg_ids(pw, r.inputs)[1], _kegg_ids(pw, r.outputs)[1]
    say, drawn = set(), set()
    for rid, ec in ecs.items():
        if mine and ec and not mine & ec:  # R02394 (EC 1.3.3.5, oxygen) is not the NAD step the run has (EC 1.3.1.24)
            continue
        for kind, sub, prod in arrow.get(rid, []):
            if kind == "irreversible" and ki and ko:
                drawn |= sub | prod
                same, opp = bool(ki & sub) and bool(ko & prod), bool(ki & prod) and bool(ko & sub)
                if same != opp:
                    say.add("same" if same else "opposite")
    return ("opposite" if say == {"opposite"} else "same" if say == {"same"} else ""), drawn


def _unchemical(pw: Any, r: Any) -> bool:
    """Turning would make water a product of an EC 3 hydrolase, or oxygen a product of an EC 1.x.3 oxidase (KGML draws R00648 and R00657
    in the salvage direction): the arrow is a map's, the enzyme class is the reaction's. The step's outputs after the turn are its inputs now."""
    ecs = set(r.ec) | {x for pid in r.enzymes if (p := pw.protein(pid)) is not None for x in p.ec}
    new = {c.kegg for p in r.inputs if (c := pw.compound(p.ref)) is not None}
    return (WATER in new and any(x.startswith("3.") for x in ecs)) or (OXYGEN in new and any(re.match(r"1\.\d+\.3\.", x) for x in ecs))


def _keep(status: str, left: set, right: set, made: set, eaten: set, s_made: set, s_eaten: set) -> tuple[bool, bool]:
    """(keep the direction, the route asks for the turn). A possible step keeps it when the route fits it as it is and not turned; a solid step
    is turned only when the paper's own (stated) steps ask for it and nothing fits it as it is."""
    fits_now, fits_turned = bool(left & made or right & eaten), bool(right & made or left & eaten)
    if status != "possible":
        fits_turned = bool(right & s_made or left & s_eaten)
        return fits_now or not fits_turned, fits_turned
    return fits_now and not fits_turned, fits_turned


def orient(pw: Any, f: Any) -> dict:
    """Turn the database steps that run against KEGG's map arrow and against the route. Records run["orient"]."""
    out: dict = {"turned": [], "promoted": [], "kept_by_route": [], "kept_by_chemistry": []}
    pw.run["orient"] = out
    cand = {}
    for r in pw.reactions:
        ecs, ev = _cites(r), r.evidence
        if ecs and not (ecs.keys() & (NEVER_SOLID.keys() | REVERSED.keys())) and ev and all(e.kind == "db" for e in ev) \
                and not any("only possible" in (e.note or "") for e in ev) and any(_plain(e) for e in ev):
            cand[r.id] = ecs
    maps = {m for r in pw.reactions if r.id in cand for e in r.evidence for m in MAPNOTE.findall(e.note or "")}
    if not cand or not maps:
        return out
    arrow = arrows(f, maps, pw)
    weak = set(pw.run.get("weak_direction", []))
    solid = [x for x in pw.reactions if x.status != "possible"]  # built once: a step orient promotes below does not count
    uses: dict[str, int] = {}
    for x in solid:
        for p in x.inputs + x.outputs:
            uses[p.ref] = uses.get(p.ref, 0) + 1
    skip = GUARD | {c.kegg for c in pw.compounds if c.kegg and uses.get(c.id, 0) >= HUB}  # as kegg_onesided: hubs and job 41's GUARD decide nothing
    chain = lambda xs: ({k for x in xs for k in _kegg_ids(pw, x.outputs)[1]} - skip, {k for x in xs for k in _kegg_ids(pw, x.inputs)[1]} - skip)  # noqa: E731
    base = [x for x in solid if x.id not in weak]
    for r in [x for x in pw.reactions if x.id in cand]:
        verdict, drawn = _verdict(pw, r, arrow, cand[r.id])
        if verdict != "opposite":
            continue
        made, eaten = chain([x for x in base if x.id != r.id])  # the step itself is no support for itself
        s_made, s_eaten = chain([x for x in base if x.id != r.id and x.status == "stated"])  # only the paper's own steps ask a solid step to turn
        left, right = _kegg_ids(pw, r.inputs)[1] & drawn - skip, _kegg_ids(pw, r.outputs)[1] & drawn - skip
        if _unchemical(pw, r):
            out["kept_by_chemistry"].append(r.id)
            continue
        keep, fits_turned = _keep(r.status, left, right, made, eaten, s_made, s_eaten)
        if keep:
            out["kept_by_route"].append(r.id)  # the route outranks the map arrow; a solid step is turned only when a stated step asks for it alone
            continue
        names = lambda parts: " + ".join(c.name for p in parts if (c := pw.compound(p.ref)))  # noqa: E731
        was = f"{names(r.inputs)} -> {names(r.outputs)}"
        why = "KEGG's map arrow (KGML) runs the other way" + ("; the route agrees (a solid step makes its new substrate or uses its new product)" if fits_turned else "")
        r.inputs, r.outputs = r.outputs, r.inputs
        r.evidence = [dataclasses.replace(e, note=(e.note or "") + "; direction turned: " + why) if e.accession in cand[r.id] else e for e in r.evidence]
        pw.note(r.id, "info", f"Direction turned ({why}); it was written {was}.")
        out["turned"].append(r.id)
        if r.status == "possible":
            _promote(pw, r, right, left, [x for x in solid if x.id != r.id], made, eaten, out)
    return out


def _promote(pw: Any, r: Any, left: set, right: set, solid: list, made: set, eaten: set, out: dict) -> None:
    """The grow rule for a step just turned (left, right: its KEGG ids now): its substrate is made or used by a solid step, or its product is
    used by one, and not both sides touch the chain; the organism has a gene (the KEGG evidence says so); no solid step has its main
    compounds or runs it back."""
    li, ri = _kegg_ids(pw, r.inputs)[0], _kegg_ids(pw, r.outputs)[0]
    tl, tr = left & (made | eaten), right & (made | eaten)
    if not (bool(tl) != bool(tr) and (tl or tr & eaten)) or li & ri:
        return
    if not any(GENES.search(e.note or "") for e in r.evidence if _plain(e)):
        return
    for x in solid:
        a, b = _kegg_ids(pw, x.inputs)[0], _kegg_ids(pw, x.outputs)[0]
        if (a, b) == (li, ri) or (li & b and ri & a):
            return
    r.status, r.reversible = "filled", None
    pw.run.setdefault("weak_direction", []).append(r.id)
    pw.note(r.id, "info", "Direction turned, then taken as the frame takes a map step chained to a solid step (a shared compound, KEGG's direction, a gene in the organism): it is filled.")
    out["promoted"].append(r.id)
