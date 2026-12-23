"""Pairs of compound names in one extraction that mean the same compound (plant report fix 4).

The pairs go to the merger as synonym pairs, so the two names become one element and every reference joins.
Rules, each over the names of this run only:
1. A trailing "(ABBR)" that abbreviates words of the same name: "malonyl-acyl carrier protein (ACP)" is
   "malonyl-ACP", and the long form is read as the short one in every other name ("acyl carrier protein"). The bracket
   stands alone, after a space: "glutaminyl-tRNA(Gln)" defines nothing.
2. A three-letter amino acid code is the amino acid: "Lys" is "lysine".
3. An L- or trans- prefix joins the bare name only when the run uses no other prefix for it: "L-proline" and
   "proline" join; "lysine" never joins when "D-lysine" is also named; D-, cis-, (R)/(S) and (E)/(Z) never join.
4. A name with one locant inside it joins the same name with none, when only one located form is used:
   "glutamic semialdehyde" and "glutamic-5-semialdehyde". A leading locant (2-hydroxybenzoate), a trailing
   number (GA3, NO3-) or a locant list (1,6-) never counts.
5. A one-letter typo in a name over 12 characters: two swapped letters, or a doubled letter added or dropped;
   never a changed letter, a digit, a Roman numeral, a chain of four or the first letter ("carboxlyate" and
   "carboxylate" join; "hexadecanoate" and "hexadecenoate", "sulfide" and "sulfite", "Fe(II)" and "Fe(III)" never).
Currency molecules are left to their own rules. Ids are not known yet; after the ChEBI lookup a joined pair
whose names map to different molecules gets a warn note (lookup/compounds.py check_joins).
# New code; the old code had a fixed alias list instead (src/t2pw/pipeline/name_keys.py:147).
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from ..lookup import abbrev
from ..vendor.currency import is_currency
from .merge import name_key

TRAIL = re.compile(r"^(.*\S)\s+\(([^()]+)\)$")
STEREO = re.compile(r"^(l|d|trans|cis|\([rsez]\))-(?=\w)", re.I)
JOINABLE = {"l", "trans"}  # the other prefixes only block a join (D-serine, cis-zeatin, (R)-lactate)
AMINO = {k: v for k, v in abbrev.COMMON.items() if len(k) == 3 and k[0].isupper() and k[1:].islower()
         and v.startswith("L-")} | {"Gly": "glycine"}
LOCANT = re.compile(r"(?<=[A-Za-z\s-])(\d+)-(?=[A-Za-z])")
MIN_TYPO = 13


def _long_part(short: str, outer: str) -> Optional[str]:
    """The words of ``outer`` that ``short`` abbreviates, cut at a hyphen when the first word is joined to them."""
    best = abbrev._valid_pair(short, outer)
    if not best:
        return None
    head, _, rest = best.partition(" ")
    for i, ch in enumerate(head):
        if ch == "-" and head[i + 1:i + 2].lower() == short[0].lower():
            return head[i + 1:] + (" " + rest if rest else "")
    return best


def _defs(names: Iterable[str]) -> dict[str, str]:
    """{long form: short form} from names written as "... long form (SF)"."""
    out: dict[str, str] = {}
    for n in names:
        m = TRAIL.match(n.strip())
        if m and abbrev.looks_abbrev(m.group(2).strip()):
            long = _long_part(m.group(2).strip(), m.group(1))
            if long:
                out[long] = m.group(2).strip()
    return out


def _canon(name: str, defs: dict[str, str]) -> str:
    s = name.strip()
    m = TRAIL.match(s)
    if m and m.group(2).strip() in defs.values():
        s = m.group(1)
    for long, short in sorted(defs.items(), key=lambda x: -len(x[0])):
        s = re.sub(r"(?<![A-Za-z0-9])" + re.escape(long) + r"(?![A-Za-z0-9])", short, s, flags=re.I)
    return AMINO.get(s, s)


def _one_edit(a: str, b: str) -> bool:
    """Two swapped letters, or a doubled letter added or dropped; never at the start and no digit. A changed
    letter is chemistry, not a typo: sulfide and sulfite, amine and amide, (R)- and (S)-. So are letters that
    count: a Roman numeral (Fe(II), Fe(III)) and four in a row (a chain, SSS and SSSS; "acetyllysine" has three)."""
    if a == b or abs(len(a) - len(b)) > 1 or re.sub(r"\D", "", a) != re.sub(r"\D", "", b):
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if i == 0:
        return False
    long, short = (a, b) if len(a) > len(b) else (b, a)
    changed = a[i:i + 2] if len(a) == len(b) else long[i]
    if not changed.isalpha() or set(changed) <= set("ivx"):
        return False
    if len(a) == len(b):
        return a[i:i + 2] == b[i + 1:i - 1:-1] and a[i + 2:] == b[i + 2:]
    return long[i + 1:] == short[i:] and long[i] in (long[i - 1], long[i + 1:i + 2]) and long[i] * 4 not in long


def pairs(names: Iterable[str]) -> list[tuple[str, str, str]]:
    """(name, name, rule) for every join found."""
    names = [n for n in dict.fromkeys(x.strip() for x in names) if n and not is_currency(n)]
    defs = _defs(names)
    out: list[tuple[str, str, str]] = []
    by_canon: dict[str, str] = {}
    for n in names:
        k = name_key(_canon(n, defs))
        if k in by_canon and name_key(by_canon[k]) != name_key(n):
            out.append((by_canon[k], n, "abbreviation" if n in AMINO or by_canon[k] in AMINO else "short form"))
        by_canon.setdefault(k, n)
    reps = list(by_canon.items())  # (canonical key, first name)
    groups: dict[str, dict[str, list[str]]] = {}
    for k, n in reps:
        c = _canon(n, defs)
        m = STEREO.match(c)
        base, pre = (name_key(c[m.end():]), m.group(1).lower()) if m else (k, "")
        groups.setdefault(base, {}).setdefault(pre, []).append(n)
    for base, by_pre in groups.items():
        named = [p for p in by_pre if p]
        if "" in by_pre and len(named) == 1 and named[0] in JOINABLE:
            a, b = by_pre[""][0], by_pre[named[0]][0]
            out.append((a, b, "abbreviation" if a in AMINO or b in AMINO else "stereo prefix"))
    keys = [k for k, _ in reps]
    canon = {n: _canon(n, defs) for _, n in reps}
    for _, n in reps:
        if re.search(r"\d", canon[n]):
            continue
        located = [n2 for _, n2 in reps if len(LOCANT.findall(canon[n2])) == 1 and len(re.findall(r"\d+", canon[n2])) == 1
                   and name_key(LOCANT.sub("", canon[n2])) == name_key(canon[n])]
        if len(located) == 1:
            out.append((n, located[0], "locant"))
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if min(len(a), len(b)) >= MIN_TYPO and _one_edit(a, b):
                out.append((by_canon[a], by_canon[b], "one-letter difference"))
    return out
