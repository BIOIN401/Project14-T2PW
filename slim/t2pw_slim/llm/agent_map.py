"""The kegg_map tool of the search loop (job 40): KEGG pathway ids by name, so the model stops guessing them.

Jobs 37 and 38 found the model asking for hsa00190 eight times, or a map id it remembered wrongly. KEGG answers
``list/pathway/<organism code>`` (every pathway of the organism: ``path:hsa00232<TAB>Caffeine metabolism - Homo sapiens (human)``) and
``find/pathway/<words>`` (reference maps by name: ``path:map00232<TAB>Caffeine metabolism``). Both go through the cached fetcher.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..lookup.kegg_parse import _get, _q

HITS = 8
SKIP = {"the", "and", "of", "metabolism", "pathway", "biosynthesis", "degradation", "cycle", "cycles", "synthesis"}  # too common to decide a match alone


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.casefold())


def find_maps(f: Any, code: Optional[str], name: str) -> list[str]:
    """Lines 'id | title | reference map' for the pathways whose title holds every word of ``name`` (the best match only; one shared word of several is none)."""
    want = [w for w in _words(name) if w not in {"the", "and", "of"}]
    key = [w for w in want if w not in SKIP] or want
    rows: dict[str, tuple[str, str]] = {}
    if code:
        for ln in _get(f, f"list/pathway/{code}").splitlines():
            pid, _, title = ln.partition("\t")
            if title:
                rows[pid.removeprefix("path:")] = (title.strip(), "map" + pid[-5:])
    for ln in _get(f, "find/pathway/" + _q(" ".join(key))).splitlines():
        pid, _, title = ln.partition("\t")
        if title and pid.removeprefix("path:") not in rows:
            rows[pid.removeprefix("path:")] = (title.strip(), pid.removeprefix("path:"))
    scored = []
    for pid, (title, ref) in rows.items():
        got = len(set(key) & set(_words(title)))
        if got and (got == len(key) or got >= 2):  # one shared word of several ("cycle") is no match
            scored.append((-got, not pid.startswith(code or "map"), pid, title, ref))
    scored.sort()
    best = scored[0][0] if scored else 0
    return [f"{pid} | {title} | reference {ref}" for g, _, pid, title, ref in scored if g == best][:HITS]
