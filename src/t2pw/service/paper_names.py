"""Names an entity has in ONE paper: the shared reader of the paper's own abbreviations (F2 counter and F7 own-paper sources).

``paper_abbreviations(text, ents)``: ``ents`` is any list of objects with ``.key`` and ``.aliases`` (the recorded names). An abbreviation the
PAPER defines for exactly one entity, written "full name (ABBR)" or "ABBR (full name)" where the full name is a recorded alias, is a
synonym of that entity for this paper only. It is ambiguous, and used by neither entity, when it is defined for two entities, equals a
recorded name of another entity, or is defined elsewhere in the text as the initials of another phrase ("(AA)" after "amino acid").
Returns ``({abbreviation: entity key}, [ambiguous abbreviations])``. No model, no network, nothing written.
"""
from __future__ import annotations

import difflib
import re
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

# currency molecules: never a "main" participant of a step
COFACTORS = {"atp", "adp", "amp", "gtp", "gdp", "nad", "nadh", "nad+", "nadp", "nadph", "nadp+", "fad", "fadh2", "h+", "h2o", "water", "pi", "ppi", "coa",
             "co2", "o2", "h2o2", "hydrogen", "hydrogen ion", "diphosphate", "pyrophosphate", "phosphate", "proton", "oxygen", "carbon dioxide",
             "adenosine triphosphate", "adenosine diphosphate", "adenosine monophosphate", "s-adenosylmethionine", "sam", "tetrahydrobiopterin"}
_ABBR = r"[A-Za-z][A-Za-z0-9\-/+']{1,14}"


def norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9+]+", " ", str(s or "").casefold()).strip()


def alias_re(alias: str) -> "re.Pattern[str]":
    """A whole-word pattern for a name: spaces and hyphens are one, "Aa DHAADH" is "AaDHAADH"; short and gene-like names are case-sensitive."""
    body, prev = "", ""
    for ch in alias.strip():
        if ch in " -‐‑‒–":
            if not body.endswith(r"[\s\-]+"):
                body += r"[\s\-]+"
        elif ch == "(":
            body += r"\s?\("
        elif ch.isupper() and prev.islower():
            body += r"\s?" + re.escape(ch)
        else:
            body += re.escape(ch)
        prev = ch
    cs = len(alias) <= 5 or alias.isupper() or re.search(r"[A-Z].*[A-Z]|\d", alias) is not None
    return re.compile(r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])", 0 if cs else re.I)


def _looks_abbr(a: str) -> bool:
    return len(re.findall(r"[A-Z0-9]", a)) >= 2


def _letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.casefold())


def fits(abbr: str, name: str, strict: bool = False) -> bool:
    """The abbreviation could be made from the name: its first letter is the name's first letter and its letters occur in the name in order
    (one letter may be missing when it has three or more: DMK = demethylmenaquinone; ``strict``: none). Digits are ignored (E1 = estrone); a one-letter
    abbreviation needs a digit. KAPA is not "aminopelargonic acid", GMP is not "cyclic GMP", DMAPP is not "pyrophosphate"."""
    a, n = _letters(abbr), _letters(name)
    if not a or not n or a[0] != n[0] or (len(a) == 1 and not re.search(r"\d", abbr)):
        return False
    pos, miss = 0, 0
    for ch in a:
        i = n.find(ch, pos)
        if i < 0:
            miss += 1
        else:
            pos = i + 1
    return miss <= (1 if len(a) >= 3 and not strict else 0)


_FIGURE = re.compile(r"^(?:figs?|figures?|tables?|supplementary|refs?|equations?|\d+[a-z]?)\.?$", re.I)  # "SA (Supplementary Fig. 16b)"
_STOPWORDS = {"and", "or", "the", "both", "a", "an", "of", "in", "to", "as", "is", "are", "was", "were", "with", "by", "for", "that", "which", "from", "on", "at", "not", "no"}


def _same_meaning(x: str, aliases: List[str]) -> bool:
    """x is (a form of) one of the entity's own names: its letters contain, or are contained in, a recorded name's, or nearly equal it (typos)."""
    lx = _letters(x)
    return any(lx and la and (la in lx or lx in la or difflib.SequenceMatcher(None, lx, la).ratio() >= 0.85) for la in (_letters(a) for a in aliases))


def _second_meaning(ab: str, words: List[str], aliases: List[str], whole: bool = False) -> bool:
    """``words`` (cut at a comma or bracket) read as the long form of ``ab``: at least two parts (spaces or hyphens), no stop word first,
    the letters of ab in order, not the abbreviation's own derivative ("MPT-AMP"), not the entity's own name."""
    for k in ([len(words)] if whole else range(1, len(words) + 1)):
        if not 1 <= k <= 7:
            continue
        x = " ".join(words[:k])
        if words[0].casefold() in _STOPWORDS or any(_FIGURE.match(w) for w in words[:k]) or len(re.split(r"[\s\-]+", x)) < 2 or k > len(_letters(ab)) + 1:
            continue
        if fits(ab, x, strict=True) and not _same_meaning(x, aliases) and ab.casefold() not in x.casefold():
            return True
    return False


def _other_meaning(text: str, ab: str, aliases: List[str]) -> bool:
    """The paper gives ``ab`` a second meaning anywhere: "words (AB)", "AB (words)", "AB, words" / "AB: words" / "AB = words", where the
    words fit the letters and are not the entity's own name. Exact case."""
    rx = r"(?<![0-9A-Za-z])" + re.escape(ab) + r"(?![0-9A-Za-z])"
    for m in re.finditer(rx, text):
        before, after = text[max(0, m.start() - 90): m.start()], text[m.end(): m.end() + 90]
        if re.search(r"\(\s*$", before):  # "words (AB)": the words are read backwards from the bracket, up to a comma / bracket / full stop
            seg = re.split(r"[,;.()\[\]:]", re.sub(r"\s*\(\s*$", "", before))[-1].split()
            if any(_second_meaning(ab, seg[i:], aliases, True) for i in range(len(seg))):
                return True
        for g in (re.match(r"\s*\(([^()]{3,70})\)", after), re.match(r"\s*[,:=]\s*([^.;()]{3,70})", after)):
            if g and _second_meaning(ab, re.split(r"[,;]", g.group(1))[0].split(), aliases):
                return True
    return False


def paper_abbreviations(text: str, ents: List[Any]) -> Tuple[Dict[str, str], List[str]]:
    defs: Dict[str, Set[str]] = defaultdict(set)
    for e in ents:
        for a in e.aliases:
            if len(a) < 4:
                continue
            own = re.match(r"^(.*\S)\s*\(([^()\s][^()]*)\)$", a)  # the row's own name "irinotecan (CPT-11)": its bracket is a recorded synonym
            if own and _looks_abbr(own.group(2)) and not re.fullmatch(r"[A-Za-z]\d+[A-Za-z]?", own.group(2)):  # not a mutation or residue ("(P26L)")
                defs[own.group(2)].add(e.key)
            for m in alias_re(a).finditer(text):
                head = text[max(0, m.start() - 1): m.start()]
                if head != "-":  # "L-aspartate (LOLA)": the recorded name is the tail of a longer one
                    d = re.match(r"\s*\(\s*(%s)\s*\)" % _ABBR, text[m.end(): m.end() + 30])
                    if d and _looks_abbr(d.group(1)) and fits(d.group(1), a):
                        defs[d.group(1)].add(e.key)
                d = re.search(r"(?<![\-A-Za-z0-9])(%s)\s*\(\s*$" % _ABBR, text[max(0, m.start() - 30): m.start()])
                if d and _looks_abbr(d.group(1)) and re.match(r"\s*\)", text[m.end(): m.end() + 5]) and fits(d.group(1), a):
                    defs[d.group(1)].add(e.key)
    by_key = {e.key: e for e in ents}
    ok: Dict[str, str] = {}
    bad: List[str] = []
    for ab, keys in defs.items():
        others = {e.key for e in ents for a in e.aliases if a == ab or (len(ab) > 3 and norm(a) == norm(ab))} - keys
        if len(keys) > 1 or others:
            bad.append(ab)
            continue
        if _other_meaning(text, ab, list(by_key[next(iter(keys))].aliases)):
            bad.append(ab)
        else:
            ok[ab] = next(iter(keys))
    return ok, sorted(bad)
