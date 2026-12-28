"""Job 278: the words for where a step's place comes from, when the paper gives none. Read by the chain picture, the list under
the map and the map's place badge."""
from __future__ import annotations

import re

from ..model import Pathway

UNKNOWN = "from the pathway"


def words(place_from: str | None) -> str:
    """``place_from``: the two forms build/place_infer.py writes name the steps beside it; every other text names a database record."""
    if not place_from:
        return UNKNOWN
    return "from next steps" if place_from.startswith(("the steps next", "the one step")) else "from a database"


def badges(svg: str, pw: Pathway) -> str:
    """The finished map with each place badge saying its source. Run after the drawing is chosen, so the choice reads the same
    text as before; the new words are shorter, so each badge keeps its box. A badge of several steps whose words differ, and a
    transport's, stay as they are."""
    of = {f"rxn_{r.id}": words(r.place_from) for r in pw.reactions}

    def swap(m: re.Match) -> str:
        said = {of.get(k, UNKNOWN) for k in m[1].split()}
        return f' data-k="{m[1]}"{m[2]}>place: {said.pop() if len(said) == 1 else UNKNOWN}</text>'

    return re.sub(rf' data-k="([^"]*)"((?:(?! data-k=").)*?)>place: {UNKNOWN}</text>', swap, svg, flags=re.S)
