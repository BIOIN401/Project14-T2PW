"""Which KEGG modules a pathway name is about (job 438: moved out of kegg.py)."""
from __future__ import annotations

import re

from ..inputs.target import target_of
from ..llm.second_look import _norm


def _t(s: str) -> str:
    return re.sub(r"^(l|d|dl) ", "", _norm(s))


def modules(rows: list[list[str]], name: str):
    """The modules whose name is about the target, in KEGG's order: a biosynthesis name needs a module that makes it (its
    product is the target), a degradation name one that starts from it, any other name either, but by its product only a
    biosynthesis module (job 79: "Histidine degradation ... => glutamate" is not glutamate metabolism). A module whose name
    says neither (M00047 "Creatine pathway") also fits a biosynthesis or degradation name when its subject is the target."""
    target = _t(target_of(name))
    bio, deg = re.search(r"(?i)synthesis|anabolism", name), re.search(r"(?i)degradation|catabolism", name)
    later, loose, got = [], [], False  # job 27: "Gibberellin A12 biosynthesis, plants, GAPP => GA12" is the biosynthesis of its subject, though the
    for mid, mname in rows:  # product is written "GA12": taken after every module that fits as before, so no earlier pick changes
        parts = [p.strip() for p in mname.split("=>")]
        bare = lambda x: _t(re.sub(r"(?i)\b(biosynthesis|synthesis|degradation|catabolism|pathway|cycle)\b", " ", re.sub(r"(?<=\s)\([^)]*\)", " ", x)))  # noqa: E731  # a gloss follows a space; "(S)-X" keeps its bracket
        head = parts[0].split(",")
        subj = bare(head[0])  # job 438: a bracket is a gloss; a later clause ("C5 isoprenoid biosynthesis, non-mevalonate pathway") can be the subject
        prods = [_t(parts[-1]), *(_t(x) for x in re.split(r"/|(?<!\d),|,(?!\d)", parts[-1]))] if len(parts) > 1 else []  # the whole product too; no split inside "3,6-dimethyl"
        made = any(x == target for x in prods) and "biosynthesis" in mname.lower()
        nearly = any(re.fullmatch(re.escape(target) + r" \w", x) for x in prods) and "biosynthesis" in mname.lower()  # "heme" for "heme A": only when nothing fits exactly
        clauses = head[1:] if len(parts) == 1 and not bio and not deg else []  # a clause after the comma, only where no substrate clause can be read as one
        uses = target in {subj, *(bare(x) for x in clauses)}
        kind_ok = ("biosynthesis" in mname.lower()) if bio else ("degradation" in mname.lower()) if deg else True
        plain = (bio or deg) and not re.search(r"(?i)synthesis|degradation|catabolism|anabolism", mname)
        fit = lambda m: (kind_ok and ((uses if deg else m) or (not bio and not deg and (m or uses)))) or (plain and uses)  # noqa: E731
        if fit(made):
            got = True
            yield mid, mname
        elif bio and uses and kind_ok:
            later.append((mid, mname))
        elif fit(nearly):
            loose.append((mid, mname))
    yield from later
    if not got and not later:
        yield from loose


def by_substrate(rows: list[list[str]], process: str, found: str):
    """Job 439: modules of ``rows`` (find/module of the process word) whose substrate clause, the part before "=>", names the compound
    a pathway name "<process> from <compound>" gives. ``found`` is KEGG find/compound text for that compound: its names
    ("CO2; Carbon dioxide") are the spellings to read."""
    names = {_t(n) for ln in found.splitlines() for n in ln.partition("\t")[2].split(";")}
    for mid, mname in rows:
        left, arrow, _ = mname.partition("=>")
        head, _, rest = left.partition(",")
        if arrow and _t(process) in _t(head) and {_t(x) for x in re.split(r"[/,]", rest)} & names - {""}:
            yield mid, mname


def from_substrate(f, name: str):
    """The modules of a name "<process> from <compound>" (the name has no molecule of its own to search: "Methanogenesis from carbon dioxide")."""
    from .kegg_parse import _get, _q, search
    if not (m := re.fullmatch(r"(?i)(.+?) from (.+)", name.strip())):
        return []
    found = _get(f, "find/compound/" + _q(m[2]))
    return list(by_substrate(search(f, "module", m[1]), m[1], found)) if found else []
