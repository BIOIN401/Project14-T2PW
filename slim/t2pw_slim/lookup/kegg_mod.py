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
    later = []  # job 27: "Gibberellin A12 biosynthesis, plants, GAPP => GA12" is the biosynthesis of its subject, though the
    for mid, mname in rows:  # product is written "GA12": taken after every module that fits as before, so no earlier pick changes
        parts = [p.strip() for p in mname.split("=>")]
        bare = lambda x: _t(re.sub(r"(?i)\b(biosynthesis|synthesis|degradation|catabolism|pathway|cycle)\b", " ", re.sub(r"\([^)]*\)", " ", x)))  # noqa: E731
        head = parts[0].split(",")
        subj = bare(head[0])  # job 438: a bracket is a gloss; a later clause ("C5 isoprenoid biosynthesis, non-mevalonate pathway") can be the subject
        prods = [_t(parts[-1]), *(_t(x) for x in re.split(r"[/,]", parts[-1]))] if len(parts) > 1 else []  # the whole product too: "3,6-dimethylsalicylyl-CoA"
        made = any(x == target or re.fullmatch(re.escape(target) + r" \w", x) for x in prods) and "biosynthesis" in mname.lower()
        clauses = head[1:] if len(parts) == 1 and not bio and not deg else []  # a clause after the comma, only where no substrate clause can be read as one
        uses = target in {subj, *(bare(x) for x in clauses)}
        kind_ok = ("biosynthesis" in mname.lower()) if bio else ("degradation" in mname.lower()) if deg else True
        plain = (bio or deg) and not re.search(r"(?i)synthesis|degradation|catabolism|anabolism", mname)
        if (kind_ok and ((uses if deg else made) or (not bio and not deg and (made or uses)))) or (plain and uses):
            yield mid, mname
        elif bio and uses and kind_ok:
            later.append((mid, mname))
    yield from later
