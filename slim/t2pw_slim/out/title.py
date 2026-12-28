"""Job 276: the title's molecule under the other names the file holds, for the last clause of the glance. Text only."""
from __future__ import annotations

import re

from ..llm.second_look import TITLE_WORDS, _norm
from ..model import Pathway
from .describe_terms import _and

STEREO = re.compile(r"^(\((\d*[RSEZ](,\d*[RSEZ])*|\+|-)\)|D|L|DL|R|S|cis|trans|all-trans)-")
NO_NAME = "no molecule in the file has the name of its product."


def title_matches(pw: Pathway) -> tuple[list[str], list[str]]:
    """(one molecule per product the title names, every molecule that answers to it), by the names and synonyms the file holds:
    the exact name first, then an exact synonym, then either without one leading stereo mark. Two at the first rank that
    has any are not told apart. A title that matches nothing whole is read as "A and B"."""
    tags = lambda n: re.sub(r"<[^>]+>", "", n)  # noqa: E731
    plain = lambda n: _norm(tags(n))  # noqa: E731
    bare = lambda n: _norm(STEREO.sub("", tags(n)))  # noqa: E731
    ranks = lambda want: [[c.id for c in pw.compounds if want and want in {f(n) for n in names(c)}] for f, names in  # noqa: E731
                          ((plain, lambda c: [c.name]), (plain, lambda c: c.synonyms), (bare, lambda c: [c.name, *c.synonyms]))]
    title = TITLE_WORDS.sub(" ", pw.name)
    parts = [title] if any(ranks(plain(title))) else re.split(r"\band\b", title)
    best, every = [], []
    for found in (ranks(plain(p)) for p in parts):
        first = next((x for x in found if x), [])
        best += first if len(first) == 1 else []
        every += [c for x in found for c in x]
    return list(dict.fromkeys(best)), list(dict.fromkeys(every))


def named(route, glance: str) -> str:
    """The glance with its last clause put right. Run after the word budget, so the route is told as before."""
    t = route.t
    made = {p.ref for r in route.by.values() for p in r.outputs + (r.inputs if r.reversible else [])}
    best, every = title_matches(t.pw)
    if glance.endswith(NO_NAME):
        if hit := [c for c in best if c in made]:
            verb = "confirmed steps make" if len(hit) > 1 else "a confirmed step makes"
            return f"{glance.removesuffix(NO_NAME)}{verb} {t.names(hit)}, named in its title."
        if best:  # "what the file calls": the entry may be a class name, and members of the class may well be made
            return f"{glance.removesuffix(NO_NAME)}no confirmed step makes what the file calls {t.names(best)}."
    elif t.targets and glance.endswith(f"no confirmed step makes {_and(sorted({t.name(i) for i in t.targets}))}."):
        if len(other := [c for c in every if c in made]) == 1:
            return f"{glance[:-1]} by that name; one makes {t.name(other[0])}."
    return glance
