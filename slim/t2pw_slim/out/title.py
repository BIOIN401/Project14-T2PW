"""Job 276: the last clause of the glance, on the title's molecule under another name. Text only."""
from __future__ import annotations

import re

from ..inputs.target import STRIP
from ..llm.second_look import by_name, title_matches
from .describe_terms import _and


def named(route, glance: str) -> str:
    """Run after the word budget, so the route is told as before."""
    t = route.t
    if not (glance.endswith(("all joined.", "separate pieces.")) and re.search(r"(?i)synthesis", t.pw.name)):
        return glance
    made = {p.ref for r in route.by.values() for p in r.outputs + (r.inputs if r.reversible else [])}
    best, every = title_matches(t.pw)
    own = set(by_name(t.pw, [re.sub(STRIP, " ", t.pw.name)]))
    if not own and (hit := [c for c in best if c in made]):
        verb = "confirmed steps make" if len(hit) > 1 else "a confirmed step makes"
        return f"{glance[:-1]}, and {verb} {t.names(hit)}, named in its title."
    if own and not own & made and len(other := [c for c in every if c in made]) == 1:
        said = _and(sorted({t.name(i) for i in own}))
        return f"{glance[:-1]}, and no confirmed step makes {said} by that name; one makes {t.name(other[0])}."
    return glance
