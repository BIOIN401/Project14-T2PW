"""UniProt's curated pathway line as a source of steps (job 98, ERRORS.md A79).

A reviewed entry carries lines like "<class>; <pathway>; <product> from <substrate>: step n/m". The organism's enzymes whose line
states a step of the run's pathway give one Rhea reaction each, per line. A new step is `filled`, a step the file already has is joined and
keeps its status. build/scope.py holds a step that nothing else backs to the link rule: it must share a main compound with a step
that belongs, else it is `possible`.
"""
from __future__ import annotations

import re
from typing import Any

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..inputs.target import target_of
from ..llm.schema import Enzyme, Part, Step
from ..model import Evidence, Pathway
from ..vendor.currency import family, is_currency
from .http import FetchError
from .kegg_solid import _way
from .plantcyc import pathway_key
from .uniprot_go import SIZE, key, on_pathway, reactions

NOTE = "UniProt pathway line"
ROUTE = re.compile(r"; ([^;]+?) from ([^;]+?): step \d+/\d+$")


def bare(heading: str) -> str:
    """What a heading or a part of a name is about: "(S)-allantoin degradation" and "Allantoin Degradation" give "allantoin"."""
    return " ".join(re.sub(r"\([^)]*\)-?|\b(?:make|break|turnover)\b", "", key(heading)).split())


def subjects(name: str) -> set[str]:
    """ "Fucose and Rhamnose Degradation" names two."""
    return {b for p in re.split(r",\s+(?:and\s+)?|\s+and\s+", target_of(pathway_key(name))) if (b := bare(p))}


def names(name: str, line: str) -> bool:
    """The line states a step ("X from Y: step n/m") of this pathway: the heading before it is a subject of the name and does
    not run the other way (making, breaking). A line that only says a class or a membership is not taken."""
    if not ROUTE.search(line):
        return False
    head = re.split(r" via | into ", line.split("; ")[-2])[0]
    return bare(head) in subjects(name) and (not _way(name) or _way(head) in ("", _way(name)))


def step_of(line: str) -> tuple[str, int]:
    """(the route, n) of a line that ends ": step n/m"."""
    route, step = line.rsplit(": step ", 1)
    return route, int(step.split("/")[0])


def main_names(xs: list[str]) -> set[str]:
    return {x.casefold() for x in xs if not is_currency(x)}


def pick(found: list[dict], line: str, around: tuple = ()) -> tuple[dict, bool | None]:
    """(the enzyme's reaction for this line, whether to write it right to left): the first that holds most of the route's two
    ends. The direction is UniProt's physiological one, else the one that runs from the route's substrate to its product, else
    none (None): Rhea's written order says nothing. ``around``: the compounds of the route's step before and step after; another
    of the enzyme's reactions is taken instead when it shares with more of the two."""
    product, substrate = (set(g.casefold().split(" and ")) for g in ROUTE.search(line).groups())
    side = lambda r, k: {x.casefold() for x in r[k]}  # noqa: E731
    best = max(found, key=lambda r: len((product | substrate) & (side(r, "left") | side(r, "right"))))
    best = max([best, *found], key=lambda r: sum(bool(main_names(r["left"] + r["right"]) & a) for a in around))
    turned = best["turned"]
    if turned is None and (product | substrate) & (side(best, "left") | side(best, "right")):
        turned = bool(product & side(best, "left") or substrate & side(best, "right"))
    return best, turned


def directions(steps: dict) -> dict:
    """{key: (line, left, right, turned or None)} -> {key: turned or None}. An undecided step takes the direction that uses what
    the step before it in its route makes, or makes what the step after it uses; then its own neighbours can take theirs from
    it. Neighbours that say nothing, or both ways, decide nothing."""
    out = {k: v[3] for k, v in steps.items()}
    at = {k: step_of(v[0]) for k, v in steps.items()}
    while True:
        found = {}
        for k in (k for k, turned in out.items() if turned is None):
            (route, n), said = at[k], set()
            for j, (other, m) in at.items():
                if other != route or abs(m - n) != 1 or out[j] is None:
                    continue
                ins, outs = steps[j][2:0:-1] if out[j] else steps[j][1:3]
                give = main_names(outs if m < n else ins)  # what the neighbour hands over, or waits for
                keep, turn = steps[k][1:3] if m < n else steps[k][2:0:-1]
                said |= {False} if give & main_names(keep) else set()
                said |= {True} if give & main_names(turn) else set()
            if len(said) == 1:
                found[k] = said.pop()
        if not found:
            return out
        out.update(found)


def as_file(side: list[str], mine: list[str]) -> list[str]:
    """Rhea's names, a side molecule as the file writes it, else its charge as KEGG does: "H(+)" joins "H+" and "NH4(+)" the
    file's "Ammonia", so a joined step holds no molecule twice."""
    said = {f: n for n in mine if (f := family(n))}
    return [said.get(family(n)) or re.sub(r"\((\d?[+-]+)\)$", r"\1", n) for n in side]


def lines(entry: dict) -> list[str]:
    return [v for c in entry.get("comments") or [] if c.get("commentType") == "PATHWAY" for t in c.get("texts") or []
            if "[regulation]" not in (v := t["value"].strip().rstrip("."))]


def frame(pw: Pathway, f: Any) -> None:
    """Add the steps. A new one whose direction nothing gives is `possible`."""
    want = subjects(pw.name)
    if not (pw.taxon and want):
        return
    try:
        found = on_pathway(f, sorted(want), pw.taxon)
    except FetchError as e:
        pw.note("pathway", "warn", f"UniProt could not be reached ({e}), so no step was taken from its pathway lines.")
        return
    if len(found) >= SIZE:
        pw.note("pathway", "info", f"UniProt pathway lines: only the first {SIZE} entries were read.")
    take: dict[str, tuple] = {}  # Rhea id -> (record, its genes, the first line, right to left or None)
    mine = [(line, rx) for e in found if (rx := reactions([e])[0]) for line in lines(e) if names(pw.name, line)]
    held: dict[tuple, set] = {}  # (route, n) -> the main compounds of the reactions first picked for that step
    for line, rx in mine:
        r = pick(rx, line)[0]
        held.setdefault(step_of(line), set()).update(main_names(r["left"] + r["right"]))
    for line, rx in mine:
        route, n = step_of(line)
        r, turned = pick(rx, line, tuple(held.get((route, m), set()) for m in (n - 1, n + 1)))
        take.setdefault(r["id"], (r, {}, line, turned))[1].update(dict.fromkeys(r["genes"]))
    if not take:
        return
    way = directions({k: (line, r["left"], r["right"], turned) for k, (r, _, line, turned) in take.items()})
    steps = []  # (Rhea id, record, genes, line, inputs, outputs)
    for rhea, (r, genes, line, _) in take.items():
        left, right = (as_file([re.sub(r"^(?:a|an) ", "", x) for x in r[k]], [c.name for c in pw.compounds])
                       for k in ("left", "right"))
        steps.append((rhea, r, genes, line, right if way[rhea] else left, left if way[rhea] else right))
    every = [n for *_, i, o in steps for n in i + o] + [c.name for c in pw.compounds]
    m = Merger(pw, [(a, b) for a, b, _ in pairs(every)])
    for c in pw.compounds:
        for x in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(x)), c)
    old, unsure = {x.id: x.status for x in pw.reactions}, set()
    for rhea, r, genes, line, ins, outs in steps:
        ec = None if r["ec"] == "-" else r["ec"]
        ev = Evidence(kind="db", db="Rhea", accession=rhea, note=f"{NOTE} of {', '.join(genes)}: {line}")
        x = m.add_step(Step(kind="reaction", inputs=[Part(c, None) for c in ins], outputs=[Part(c, None) for c in outs],
                            enzymes=[Enzyme(g, g, ec) for g in genes], place=None, from_place=None, to_place=None, cargo=[],
                            reversible=None, certainty="possible", quote="", scope=""), ev)
        if way[rhea] is None and x.id not in old:
            unsure.add(x.id)
            pw.note(x.id, "info", "Neither UniProt nor the neighbouring steps of its route give a direction, so it is only possible.")
        elif way[rhea] is not None:
            unsure.discard(x.id)  # a second reaction of the same compounds gives the direction
    for x in pw.reactions:
        x.status = old.get(x.id, "possible" if x.id in unsure else "filled")  # never stated; a joined one keeps its status
    added = len({x.id for x in pw.reactions} - old.keys())
    pw.note("pathway", "info", f"UniProt's pathway lines gave {len(take)} reaction(s), {added} of them new.")
