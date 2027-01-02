"""An AraCyc (PlantCyc) frame for Arabidopsis rows (job 29, ERRORS.md B6).

The PMN web site and web services sit behind a bot challenge and want an account, so they are not used. PMN also
publishes its data dumps in an open bucket (no login, no key). The compounds dump of AraCyc lists, for every compound,
the reactions it is in: the reaction equation (names, in the pathway's direction), the EC number or reaction id, and
the pathway name. Pathways named like the run (``choline biosynthesis I``, ``II`` for ``Choline biosynthesis``) are taken; when none is,
those that say the run's words and a source or a gloss (pathway_match.named_like, job 440);
their reactions are steps with db evidence "PlantCyc". Same shape as lookup/reactome.py: a new step is `filled` (AraCyc is
Arabidopsis' own curated database), a step the paper already gave is joined (evidence added, the paper's status kept),
nothing is ever `stated`. A reaction with a protein class on a side, or the same molecules on both sides, is left out.
"""
from __future__ import annotations

import re
from typing import Any

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..llm.schema import Enzyme, Part, Step
from ..model import Evidence, Pathway
from .cache import request_key
from .http import FetchError
from . import pathway_match as PM
from .pathway_match import named_like
from .reactome import goes_solid

URL = "https://plantcyc-ftp.storage.googleapis.com/pmn/Pathways/Data_dumps/PMN17_December2025/compounds/aracyc_compounds.20261021"
DB = "PlantCyc"
HEAD = "Compound_id\t"
MAX_CHARS = 30_000_000  # the dump is 7 MB
MAX_PATHWAYS = 4  # variants of one pathway name (choline biosynthesis I, II, III)
ARROW = re.compile(r"\s+(?:<->|->|<-)\s+")
EC = re.compile(r"EC-(\d+\.\d+\.\d+\.[\dn]+)")


def site_for(pw: Pathway) -> bool:
    return pw.taxon == 3702 or (pw.organism or "").casefold().startswith("arabidopsis thaliana")


def pathway_key(name: str) -> str:
    """``D-galactose degradation I (Leloir pathway)`` -> ``d-galactose degradation``."""
    return re.sub(r"\s+(?:[IVX]+\s*)?(?:\([^)]*\))?\s*$", "", name.strip()).casefold()


def _side(text: str) -> list[tuple[str, float | None]]:
    out = []
    for t in text.split(" + "):
        t = re.sub(r"\[[^\]]*\]$", "", t.strip()).strip()  # the compartment tag: "D-mannopyranose[out]"
        m = re.match(r"(\d+|n) (?=\S)", t)
        t = re.sub(r"^(?:a|an) (?=\S)", "", t[m.end():] if m else t)
        if t:
            out.append((t, float(m[1]) if m and m[1] != "n" else None))
    return out


def parse(text: str, name: str) -> dict[str, list[tuple[list, list, str]]]:
    """{AraCyc pathway name: [(inputs, outputs, EC or reaction id)]} for the pathways named like ``name``, one entry per equation."""
    lines = [c for c in (l.split("\t") for l in text.splitlines()[1:]) if len(c) >= 10]
    names = {c[9] for c in lines}
    use = {n for n in names if pathway_key(n) == pathway_key(name)} or {n for n in names if named_like(n, name)}  # job 440
    out: dict[str, dict[str, tuple]] = {}
    for c in lines:
        if c[9] not in use:
            continue
        sides = ARROW.split(c[8].strip(), maxsplit=1)
        if len(sides) == 2 and c[8] not in out.setdefault(c[9], {}):
            ec = EC.search(c[7])
            out[c[9]][c[8]] = (_side(sides[0]), _side(sides[1]), ec[1] if ec else c[7])
    return {k: list(v.values()) for k, v in sorted(out.items())}


def frame(pw: Pathway, f: Any) -> dict:
    """Add the AraCyc steps. Returns {} when there are none (a note says why)."""
    if not site_for(pw):
        return {}
    try:
        text = f.get_text(URL) or ""
    except FetchError as e:
        pw.note("pathway", "warn", f"PlantCyc dump unavailable ({e}), so no step was taken from it.")
        return {}
    if not text.startswith(HEAD) or len(text) > MAX_CHARS:  # an empty answer, an error page or a changed file is not the dump: not kept
        if getattr(f, "cache", None) is not None:
            f.cache.drop(request_key("text", URL, None))
        pw.note("pathway", "warn", "PlantCyc dump unavailable (the answer was empty, too large or not the AraCyc compounds file), so no step was taken from it.")
        return {}
    every = parse(text, pw.name)
    found = dict(list(every.items())[:MAX_PATHWAYS])
    if not found:
        pw.note("pathway", "info", f'PlantCyc frame: AraCyc has no pathway named like "{pw.name}".')
        return {}
    if len(every) > MAX_PATHWAYS:
        pw.note("pathway", "info", f"PlantCyc: {len(every) - MAX_PATHWAYS} more AraCyc pathways named like \"{pw.name}\" were not taken "
                f"(the first {MAX_PATHWAYS} were): {', '.join(list(every)[MAX_PATHWAYS:])}.")
    rows = [(p, r) for p, rs in found.items() for r in rs]
    names = [n for _, (i, o, _) in rows for n, _ in i + o]
    m = Merger(pw, [(a, b) for a, b, _ in pairs(names + [c.name for c in pw.compounds])])
    for c in pw.compounds:
        for s in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
    old, skipped, ident, dashed = {x.id: x.status for x in pw.reactions}, 0, PM.identity(f), set()
    for pname, (ins, outs, acc) in rows:
        if {n for n, _ in ins} == {n for n, _ in outs} or any("[" in n for n, _ in ins + outs):
            skipped += 1  # a transport, or a protein or other class in brackets: not a metabolic step
            continue
        ev = Evidence(kind="db", db=DB, accession=acc, note=f"AraCyc pathway {pname} (PMN data dump, Dec 2025): "
                      f"{' + '.join(n for n, _ in ins)} -> {' + '.join(n for n, _ in outs)}")
        ecs = [acc] if re.fullmatch(r"\d+\.\d+\.\d+\.[\dn]+", acc) else []
        part = lambda xs: [Part(n, k) for n, k in xs]  # noqa: E731
        before = {x.id for x in pw.reactions}
        new = m.add_step(Step(kind="reaction", inputs=part(ins), outputs=part(outs), enzymes=[Enzyme(f"EC {x}", None, x) for x in ecs],
                        place=None, from_place=None, to_place=None, cargo=[], reversible=None, certainty="possible", quote="",
                        scope="core"), ev)
        if new is not None and new.id not in before and PM.settle(pw, new, ident, f"{DB} {acc}") == "dashed":  # job 440: by ids, else by EC
            dashed.add(new.id)
    for x in pw.reactions:
        x.status = old.get(x.id, "possible" if x.id in dashed else "filled")  # a new step is filled, never stated; a joined one keeps its status
        if x.id in old and (mine := next((e for e in x.evidence if e.db == DB), None)) is not None and goes_solid(x, mine):
            x.status = "filled"  # job 66: a dashed database copy that this database also gives goes solid
    added = len({x.id for x in pw.reactions} - old.keys())
    out = {"pathways": list(found), "reactions": len(rows), "added": added, "joined": len(rows) - added - skipped, "skipped": skipped}
    pw.run["plantcyc"] = out
    pw.note("pathway", "info", f"PlantCyc (AraCyc) pathway(s) {', '.join(found)} gave {added} new step(s); {out['joined']} more were "
            f"already in the pathway and now cite PlantCyc too; {skipped} were left out (transport or protein class).")
    return out
