"""The target molecule of a pathway name, and its names. Used by the pre-flight check and the name search.

The target comes from the name the way llm/second_look.py gaps() does it (line 48: strip biosynthesis, synthesis,
pathway, metabolism, degradation, cycle). Synonyms come from the ChEBI lookup the compound step already uses
(lookup/sources.py chebi_by_name for the ids, chebi_compound for the names); nothing new is queried.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..llm.second_look import _norm
from ..lookup import sources as S
from ..lookup.http import FetchError

STRIP = r"(?i)\b(biosynthesis|synthesis|pathway|metabolism|degradation|cycle)\b"  # second_look.py:48
MAX_IDS = 3  # ChEBI entries read per target (an exact label first, then exact synonyms)


def target_of(pathway_name: str) -> str:
    """The name with the strip words removed. Punctuation stays: ChEBI needs "indole-3-acetic acid", not "indole 3 acetic acid"."""
    return re.sub(r"\s+", " ", re.sub(STRIP, " ", pathway_name or "")).strip().casefold()


def _ate(n: str) -> list[str]:
    return [n[:-7] + "ate"] if n.lower().endswith("ic acid") else []  # papers write palmitate, not palmitic acid


def target_names(f: Any, pathway_name: str, cap: int = 30, missed: Optional[list] = None) -> tuple[str, list[str]]:
    """(target, [target and its ChEBI names]). A failed lookup leaves just the target and adds its error to ``missed``."""
    target = target_of(pathway_name)
    head, rest = [target] if target else [], []  # head: the target, the ChEBI labels, their -ate forms
    try:
        hits = S.chebi_by_name(f, target) if target else []
        bare = re.sub(r"^\d+h-", "", target)  # PathBank says 1H-indole-3-acetic acid, ChEBI indole-3-acetic acid
        if not hits and bare != target:
            hits = S.chebi_by_name(f, bare)
            head.append(bare)
        hits = sorted(hits, key=lambda h: h["match_type"] != "exact_label")
        for h in hits[:MAX_IDS]:
            info = S.chebi_compound(f, h["id"]) or {}
            head.append(info.get("name") or "")
            rest += info.get("synonyms") or []
    except FetchError as e:
        if missed is not None:
            missed.append(str(e))
    head = [re.sub(r"<[^>]+>", "", n) for n in head]
    rest = [re.sub(r"<[^>]+>", "", n) for n in rest]
    # traditional names ("palmitic acid") before the rest, each followed by its -ate form; ChEBI lists them alphabetically
    trad = [n for n in rest if n.lower().endswith(("ic acid", "ate"))]
    names = head + [a for n in head for a in _ate(n)] + [a for n in trad for a in [n, *_ate(n)]] + rest
    seen: dict[str, str] = {}
    for n in names:  # fewer than 4 letters: abbreviations and ratios like "14:0" (which "14.0" also matches)
        k = _norm(n)
        if sum(c.isalpha() for c in k) >= 4 and k not in seen:
            seen[k] = n
    return target, list(seen.values())[:cap]


def search_names(target: str, names: list[str], cap: int) -> list[str]:
    """Names for a title/abstract query: no digits (locants, ratios), no quotes, no "n-" prefixes, none that just contain the target."""
    t = _norm(target)
    out = [n for n in names if _norm(n) == t or (not re.search(r"\d|\"|^\w-", n) and t not in _norm(n))]
    return out[:cap]


def adds_search(name: str, names: list[str], found: bool = False, framed: bool = False) -> bool:
    """The target names are worth their own query unless they are the whole name again: the name "x biosynthesis" never searches "x".
    Job 165: when the bare target is the only extra name, it is searched only when the name search returned no candidate
    (``found``) and there is no database frame (``framed``)."""
    if not names or names == [" ".join(name.split()).casefold()]:
        return False
    return names != [target_of(name)] or not (found or framed)


def names_in(text: str, names: list[str]) -> list[str]:
    """The names that appear in the text as whole words, case-folded."""
    t = f" {_norm(text)} "
    return [n for n in names if f" {_norm(n)} " in t]
