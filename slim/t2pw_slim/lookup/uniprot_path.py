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
from ..inputs.target import _ate, target_of
from ..llm.schema import Enzyme, Part, Step
from ..model import Evidence, Pathway
from .http import FetchError
from .kegg_solid import _way
from .plantcyc import pathway_key
from .uniprot_go import SIZE, key, on_pathway, reactions

NOTE = "UniProt pathway line"
ROUTE = re.compile(r"; ([^;]+?) from ([^;]+?): step \d+/\d+$")


def bare(heading: str) -> str:
    """What a heading or a part of a name is about: "(S)-allantoin degradation" and "Allantoin Degradation" give "allantoin"."""
    s = " ".join(re.sub(r"\([^)]*\)-?|\b(?:make|break|turnover)\b", "", key(heading)).split())
    s = (_ate(s) or [s])[0]
    return re.sub(r"(?<=[a-z]{3}[^siu])s\b", "", s)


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


def pick(found: list[dict], line: str) -> tuple[dict, bool]:
    """(the enzyme's reaction for this line, whether to write it right to left): the first that holds most of the route's two
    ends. The direction is UniProt's physiological one, else the one that runs from the route's substrate to its product."""
    product, substrate = (set(g.casefold().split(" and ")) for g in ROUTE.search(line).groups())
    side = lambda r, k: {x.casefold() for x in r[k]}  # noqa: E731
    best = max(found, key=lambda r: len((product | substrate) & (side(r, "left") | side(r, "right"))))
    turned = best["turned"]
    if turned is None:
        turned = bool(product & side(best, "left") or substrate & side(best, "right"))
    return best, turned


def lines(entry: dict) -> list[str]:
    return [v for c in entry.get("comments") or [] if c.get("commentType") == "PATHWAY" for t in c.get("texts") or []
            if "[regulation]" not in (v := t["value"].strip().rstrip("."))]


def frame(pw: Pathway, f: Any) -> dict:
    """Add the steps. Returns {} when there are none."""
    want = subjects(pw.name)
    if not (pw.taxon and want):
        return {}
    try:
        found = on_pathway(f, sorted(want), pw.taxon)
    except FetchError as e:
        pw.note("pathway", "warn", f"UniProt could not be reached ({e}), so no step was taken from its pathway lines.")
        return {}
    if len(found) >= SIZE:
        pw.note("pathway", "info", f"UniProt pathway lines: only the first {SIZE} entries were read.")
    take: dict[str, tuple] = {}  # Rhea id -> (record, its genes, the first line, written right to left)
    for e in found:
        rx = reactions([e])[0]
        for line in lines(e) if rx else ():
            if names(pw.name, line):
                r, turned = pick(rx, line)
                take.setdefault(r["id"], (r, {}, line, turned))[1].update(dict.fromkeys(r["genes"]))
    if not take:
        return {}
    steps = []  # (Rhea id, record, genes, line, inputs, outputs)
    for rhea, (r, genes, line, turned) in take.items():
        left, right = ([re.sub(r"^(?:a|an) ", "", x) for x in r[k]] for k in ("left", "right"))
        steps.append((rhea, r, genes, line, right if turned else left, left if turned else right))
    every = [n for *_, i, o in steps for n in i + o] + [c.name for c in pw.compounds]
    m = Merger(pw, [(a, b) for a, b, _ in pairs(every)])
    for c in pw.compounds:
        for x in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(x)), c)
    old = {x.id: x.status for x in pw.reactions}
    for rhea, r, genes, line, ins, outs in steps:
        ec = None if r["ec"] == "-" else r["ec"]
        ev = Evidence(kind="db", db="Rhea", accession=rhea, note=f"{NOTE} of {', '.join(genes)}: {line}")
        m.add_step(Step(kind="reaction", inputs=[Part(x, None) for x in ins], outputs=[Part(x, None) for x in outs],
                        enzymes=[Enzyme(g, g, ec) for g in genes], place=None, from_place=None, to_place=None, cargo=[],
                        reversible=None, certainty="possible", quote="", scope=""), ev)
    for x in pw.reactions:
        x.status = old.get(x.id, "filled")  # a new step is filled, never stated; a joined one keeps its status
    added = len({x.id for x in pw.reactions} - old.keys())
    pw.run["uniprot_path"] = {"reactions": len(take), "added": added}
    pw.note("pathway", "info", f"UniProt's pathway lines gave {len(take)} reaction(s), {added} of them new.")
    return pw.run["uniprot_path"]
