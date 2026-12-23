"""Which organism is a quote about? (job 35, ERRORS.md A21; used by quote_org.py. No model call.)

For each quote, the QUOTE and then its PASSAGE (up to BEFORE characters ahead of the quote to AFTER characters past it, inside its paragraph) are read:
- the text names the target (species, "A. thaliana", "human", "patients", not the bare genus "Homo", which is "homo-/heterodimers") and no other species: target;
- it names another species (an abbreviation with a known epithet such as "E. coli", or a "Genus species" that is an NCBI Taxonomy scientific name),
  with or without the target: other (a text that names both is checked, it does not count as the target's);
- it names neither: the PAPER decides. A paper that names other species more often than the target (a count over its whole text, no length
  rule) is read as another organism's: unknown, checked. Any other paper is read as about the target: target.
A step with several quotes is target when any quote is.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from . import sources as S
from .http import FetchError

BEFORE, AFTER, MAX_NAMES, TRIES, CENSUS_TRIES = 500, 200, 6, 30, 40
COMMON = {"homo sapiens": ("human", "humans", "patient", "patients"), "arabidopsis thaliana": ("thale cress", "mouse-ear cress")}
NO_GENUS = {"homo"}  # "homo-dimers", "heterodimers": the bare genus is not a mention of the species
EPITHETS = {"coli", "cerevisiae", "pombe", "aureus", "elegans", "melanogaster", "musculus", "norvegicus", "subtilis", "tuberculosis", "sapiens",
            "thaliana", "sativa", "mays", "lycopersicum", "rerio", "laevis", "furiosus", "pneumoniae", "typhimurium", "pylori"}
BINOMIAL = re.compile(r"\b[A-Z][a-z]{3,} [a-z]{3,}\b")
ABBREV = re.compile(r"\b([A-Z])\. ([a-z]{3,})\b")


def target_terms(organism: str) -> re.Pattern | None:
    """The names that say a text is about the organism: the species, its genus (not "Homo"), "A. thaliana" and a few common names."""
    terms: set = set()
    for i, name in enumerate(organism.split("|")):  # "A|B": the second is the typed name (Pathway.organism_names)
        n, w = name.casefold(), name.casefold().split()
        if not w:
            continue
        terms |= {n, *COMMON.get(n, ())}
        if i == 0 or re.fullmatch(r"[A-Z][a-z]+ [a-z]+", name):  # a typed common name is only its own words ("sweet potato")
            terms |= ({w[0]} - NO_GENUS) | ({f"{w[0][0]}. {w[1]}"} if len(w) > 1 else set())
    if not terms:
        return None
    return re.compile(r"(?<![a-z])(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")(?![a-z])", re.I)


def passage(text: str, quote: str) -> str:
    """The text around a quote, inside its paragraph (a line). The quote alone when the text has no such quote (an elided quote is found by its
    longest part)."""
    q = (quote or "").strip()
    frag = max(re.split(r"\s*(?:\.\.\.|…)\s*", q) or [""], key=len).strip()[:90]
    if not frag or not text:
        return q
    m = re.search(r"\s+".join(re.escape(x) for x in frag.split()), text)
    if m is None:
        return q
    a, b = text.rfind("\n", 0, m.start()) + 1, text.find("\n", m.end())
    return text[max(a, m.start() - BEFORE):min(len(text) if b < 0 else b, m.end() + AFTER)]


def _known(f: Any, name: str, memo: dict) -> bool:
    """Is it an NCBI Taxonomy scientific name? The first failure is remembered for the run (memo["down"]) and raised again at once, so an
    outage does not cost up to CENSUS_TRIES calls for every quoted step."""
    if memo.get("down"):
        raise FetchError(memo["down"])
    if name not in memo:
        try:
            memo[name] = bool(S.ncbi_taxids(f, name))
        except FetchError as e:
            memo["down"] = str(e) or "NCBI Taxonomy could not be reached"
            raise
    return memo[name]


def species(f: Any, window: str, memo: dict, epithets: set, pat: re.Pattern) -> list[str]:
    """Other species a text names: abbreviations whose epithet is known, and "Genus species" that is an NCBI Taxonomy scientific name. A genus
    alone is no test ("This" and "Glycine" are genera), and a synonym is missed ("Bifidobacterium infantis"). Candidates NCBI does not know are
    skipped before they count against MAX_NAMES."""
    out = [f"{a}. {b}" for a, b in ABBREV.findall(window) if b in epithets]
    tries = valid = 0
    for name in dict.fromkeys(BINOMIAL.findall(window)):
        if valid >= MAX_NAMES or tries >= TRIES:
            break
        tries += 1
        if _known(f, name, memo):
            valid += 1
            out.append(name)
    return [x for x in dict.fromkeys(out) if not pat.search(x)][:3]


def census(f: Any, pat: re.Pattern, title: str, text: str, memo: dict) -> tuple[int, int, set]:
    """(times the paper names the target, times it names other species, the epithets of its species): the species are the NCBI names among its
    CENSUS_TRIES most repeated "Genus species" (twice or more) and its abbreviations with a known epithet."""
    n_t = len(pat.findall(title + "\n" + text))
    valid, tries = {}, 0
    for name, n in Counter(BINOMIAL.findall(text)).most_common():
        if n < 2 or tries >= CENSUS_TRIES:
            break
        tries += 1
        if _known(f, name, memo) and not pat.search(name):
            valid[name] = n
    eps = EPITHETS | {x.split()[1] for x in valid}
    n_o = sum(valid.values()) + sum(n for (a, b), n in Counter(ABBREV.findall(text)).items() if b in eps and not pat.search(f"{a}. {b}"))
    return n_t, n_o, eps


def judge(f: Any, pat: re.Pattern, quote: str, text: str, memo: dict, epithets: set) -> tuple[str, list[str]]:
    """("target" | "other" | "none", the other species named) for one quote, from the quote and then its passage."""
    for w in (quote or "", passage(text, quote or "")):
        names, t = species(f, w, memo, epithets, pat), bool(pat.search(w))
        if names:
            return "other", names  # a text that names both the target and another species is checked
        if t:
            return "target", []
    return "none", []
