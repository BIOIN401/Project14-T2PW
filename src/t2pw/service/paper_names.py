"""Names an entity has in ONE paper: the shared reader of the paper's own abbreviations (F2 counter and F7 own-paper sources).

``paper_abbreviations(text, ents)``: ``ents`` is any list of objects with ``.key`` and ``.aliases`` (the recorded names). An abbreviation the
PAPER defines for exactly one entity, written "full name (ABBR)" or "ABBR (full name)" where the full name is a recorded alias, is a
synonym of that entity for this paper only. It is ambiguous, and used by neither entity, when it is defined for two entities, equals a
recorded name of another entity, or is defined elsewhere in the text as the initials of another phrase ("(AA)" after "amino acid").
Returns ``({abbreviation: entity key}, [ambiguous abbreviations])``. No model, no network, nothing written.
"""
from __future__ import annotations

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


def paper_abbreviations(text: str, ents: List[Any]) -> Tuple[Dict[str, str], List[str]]:
    defs: Dict[str, Set[str]] = defaultdict(set)
    for e in ents:
        for a in e.aliases:
            if len(a) < 4:
                continue
            for m in alias_re(a).finditer(text):
                d = re.match(r"\s*\(\s*(%s)\s*\)" % _ABBR, text[m.end(): m.end() + 30])
                if d and _looks_abbr(d.group(1)):
                    defs[d.group(1)].add(e.key)
                d = re.search(r"(%s)\s*\(\s*$" % _ABBR, text[max(0, m.start() - 30): m.start()])
                if d and _looks_abbr(d.group(1)) and re.match(r"\s*\)", text[m.end(): m.end() + 5]):  # the name is the WHOLE parenthesis
                    defs[d.group(1)].add(e.key)
    names: Dict[str, Set[str]] = defaultdict(set)
    for e in ents:
        for a in e.aliases:
            names[norm(a)].add(e.key)
    by_key = {e.key: e for e in ents}
    ok: Dict[str, str] = {}
    bad: List[str] = []
    for ab, keys in defs.items():
        if len(keys) > 1 or names.get(norm(ab), set()) - keys:
            bad.append(ab)
            continue
        key = next(iter(keys))
        mine = [alias_re(a) for a in by_key[key].aliases]
        letters = re.sub(r"[^a-z0-9]", "", ab.lower())
        clash = False
        for m in re.finditer(r"\(\s*%s\s*\)" % re.escape(ab), text):
            before = text[max(0, m.start() - 80): m.start()].rstrip()
            if any(re.search(r.pattern + r"$", before, r.flags) for r in mine):
                continue
            words = re.findall(r"[A-Za-z0-9]+", before)
            if any("".join(w[0] for w in words[-k:]).lower() == letters for k in (len(letters) - 1, len(letters), len(letters) + 1) if k > 0):
                clash = True
                break
        if clash:
            bad.append(ab)
        else:
            ok[ab] = key
    return ok, sorted(bad)
