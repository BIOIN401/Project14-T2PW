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
from ..lookup import sources_more as M
from ..lookup.http import FetchError

STRIP = r"(?i)\b(biosynthesis|synthesis|pathway|metabolism|degradation|cycle)\b"  # second_look.py:48
MAX_IDS = 3  # ChEBI entries read per target (an exact label first, then exact synonyms)


def target_of(pathway_name: str) -> str:
    """The name with the strip words removed. Punctuation stays: ChEBI needs "indole-3-acetic acid", not "indole 3 acetic acid"."""
    return re.sub(r"\s+", " ", re.sub(STRIP, " ", pathway_name or "")).strip().casefold()


def _ate(n: str) -> list[str]:
    return [n[:-7] + "ate"] if n.lower().endswith("ic acid") else []  # papers write palmitate, not palmitic acid


def target_names(f: Any, pathway_name: str, cap: int = 30) -> tuple[str, list[str]]:
    """(target, [target and its ChEBI names]). A failed lookup leaves just the target."""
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
    except FetchError:
        pass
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


def names_in(text: str, names: list[str]) -> list[str]:
    """The names that appear in the text as whole words, case-folded."""
    t = f" {_norm(text)} "
    return [n for n in names if f" {_norm(n)} " in t]


# ---- a name with its locants cut off (job 50) ----------------------------------------------------------------------
# PathBank names often lose the numbers ("Methylbutanal" for 2-methylbutanal, "Oxopropanal" for 2-oxopropanal), so the exact
# ChEBI lookup finds nothing. A loose lookup (ChEBI labels and synonyms that equal the name once leading locants and stereo
# marks are removed, and PubChem) names the compound only when everything it finds is ONE molecule skeleton.

_MARK = r"(?:\d+[a-z]?|[ezrs]|cis|trans|dl|d|l|rac|xi|n|[+\-±])"
_LEAD = re.compile(rf"^(?:\({_MARK}(?:[,/]\s?{_MARK})*\)|{_MARK}(?:,{_MARK})*)-")
MAX_LOOSE = 10  # ChEBI entries read to see how many molecules a loose name stands for


def bare_key(name: str) -> str:
    """Case-folded name without its leading locants and stereo marks: "(2E)-Hexenal" and "2-hexenal" both give "hexenal"."""
    k = S._cf(name)
    while (m := _LEAD.match(k)) and m.end() < len(k):
        k = k[m.end():]
    return k


def _skeleton(info: dict, fallback: str) -> str:
    return (info.get("inchikey") or "")[:14] or fallback  # same connectivity layer: stereo forms and charge states are one molecule


def resolve_loose(f: Any, target: str) -> tuple[list[str], str]:
    """([names of the one compound the bare name stands for], note). No names: it found nothing, or the name could be several
    molecules (the note says so and the caller searches the bare name only). Nothing here guesses one of several."""
    key = bare_key(target)
    if not key or S.chebi_by_name(f, target) or S.chebi_by_name(f, re.sub(r"^\d+h-", "", target)):  # target_names uses an exact name
        return [], ""
    d = f.get_json(S.OLS4, {"q": target, "ontology": "chebi", "queryFields": "label,synonym",
                            "fieldList": "obo_id,label,synonym", "rows": 50})
    docs = ((d or {}).get("response") or {}).get("docs") or []
    ids = list(dict.fromkeys(r["obo_id"][6:] for r in docs if str(r.get("obo_id", "")).startswith("CHEBI:")
                             and (bare_key(r.get("label") or "") == key or key in [bare_key(s) for s in r.get("synonym") or []])))
    if len(ids) > MAX_LOOSE:
        return [], f'"{target}" could be many compounds (ChEBI has {len(ids)} entries named like it); only the bare name is searched.'
    infos = {i: S.chebi_compound(f, i) or {} for i in ids}
    skel: dict[str, list[str]] = {}
    for i, info in infos.items():
        skel.setdefault(_skeleton(info, "chebi:" + i), []).append(i)
    pc = M.pubchem_by_name(f, target)
    for r in pc:
        skel.setdefault(_skeleton(r, "cid:" + r["cid"]), [])
    if len(skel) > 1:
        return [], f'"{target}" could be {len(skel)} different compounds; only the bare name is searched.'
    if not skel or (len(docs) >= 50 and not pc):  # no answer, or ChEBI's list was cut off and PubChem cannot confirm it
        return [], ""
    chosen = next(iter(skel.values())) or [x for r in pc for x in M.pubchem_chebi_ids(f, r["cid"])][:1]
    names: list[str] = []
    for i in [str(c).removeprefix("CHEBI:") for c in chosen][:MAX_IDS]:
        info = infos.get(i) or S.chebi_compound(f, i) or {}
        names += [info.get("name") or ""] + (info.get("synonyms") or [])
    names = [re.sub(r"<[^>]+>", "", n) for n in names]
    if not names and pc:
        names = [pc[0].get("iupac") or ""]
    seen: dict[str, str] = {}
    for n in names:
        k = _norm(n)
        if '"' not in n and sum(c.isalpha() for c in k) >= 4 and k not in seen:
            seen[k] = n
    return list(seen.values()), f'"{target}" stands for one compound (ChEBI or PubChem); its names are searched too.'
