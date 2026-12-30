"""The title's molecule on the page: whether a confirmed step makes it (job 284), and the last clause of the glance (job 276)."""
from __future__ import annotations

import re

from ..inputs.target import STRIP
from ..llm.second_look import by_name, title_matches  # noqa: F401  tests and tests/set/marks.py import title_matches from here
from .describe_terms import _Text, _and, _solid, matched
from .sbml import shown


def title_made(t: _Text) -> str:
    """"yes", "no" or "cannot tell": does a confirmed step make the title molecule. "no" needs a match with a full formula."""
    if not re.search(r"(?i)synthesis", t.pw.name):
        return "cannot tell"
    made = {p.ref for r in t.pw.reactions if shown(r) and _solid(r) for p in r.outputs + (r.inputs if r.reversible else [])}
    return "yes" if t.targets & made else "no" if any(map(t.whole, t.targets)) else "cannot tell"


def named(route, glance: str) -> str:
    """Run after the word budget, so the route is told as before."""
    t = route.t
    if not (glance.endswith(("all joined.", "separate pieces.")) and re.search(r"(?i)synthesis", t.pw.name)):
        return glance
    made = {p.ref for r in route.by.values() for p in r.outputs + (r.inputs if r.reversible else [])}
    best, every = matched(t.pw)
    own = set(by_name(t.pw, [re.sub(STRIP, " ", t.pw.name)]))
    if not own and (hit := [c for c in best if c in made]):
        verb = "confirmed steps make" if len(hit) > 1 else "a confirmed step makes"
        return f"{glance[:-1]}, and {verb} {t.names(hit)}, named in its title."
    if own and not own & made and len(other := [c for c in every if c in made]) == 1:
        said = _and(sorted({t.name(i) for i in own}))
        return f"{glance[:-1]}, and no confirmed step makes {said} by that name; one makes {t.name(other[0])}."
    return glance
