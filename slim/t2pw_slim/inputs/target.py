"""The target molecule of a pathway name, and its names. Used by the pre-flight check and the name search.

The target comes from the name the way llm/second_look.py gaps() does it (line 48: strip biosynthesis, synthesis,
pathway, metabolism, degradation, cycle). Synonyms come from the ChEBI lookup the compound step already uses
(lookup/sources.py chebi_by_name for the ids, chebi_compound for the names); nothing new is queried.
"""
from __future__ import annotations

import re
from typing import Any

from ..llm.second_look import _norm
from ..lookup import sources as S
from ..lookup.http import FetchError

STRIP = r"(?i)\b(biosynthesis|synthesis|pathway|metabolism|degradation|cycle)\b"  # second_look.py:48
MAX_IDS = 3  # ChEBI entries read per target (an exact label first, then exact synonyms)


def target_of(pathway_name: str) -> str:
    return _norm(re.sub(STRIP, " ", pathway_name or ""))


def target_names(f: Any, pathway_name: str, cap: int = 30) -> tuple[str, list[str]]:
    """(target, [target and its ChEBI names]). A failed lookup leaves just the target."""
    target = target_of(pathway_name)
    names = [target] if target else []
    try:
        hits = sorted(S.chebi_by_name(f, target), key=lambda h: h["match_type"] != "exact_label") if target else []
        for h in hits[:MAX_IDS]:
            info = S.chebi_compound(f, h["id"]) or {}
            names += [info.get("name") or "", *(info.get("synonyms") or [])]
    except FetchError:
        pass
    names += [n[:-7] + "ate" for n in names if n.lower().endswith("ic acid")]  # papers write palmitate, not palmitic acid
    seen: dict[str, str] = {}
    for n in names:  # fewer than 4 letters: abbreviations and ratios like "14:0" (which "14.0" also matches)
        k = _norm(n)
        if sum(c.isalpha() for c in k) >= 4 and k not in seen:
            seen[k] = n
    return target, list(seen.values())[:cap]


def names_in(text: str, names: list[str]) -> list[str]:
    """The names that appear in the text as whole words, case-folded."""
    t = f" {_norm(text)} "
    return [n for n in names if f" {_norm(n)} " in t]
