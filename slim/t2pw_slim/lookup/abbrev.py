"""Abbreviations: what the paper says a short name stands for, and whether a database hit fits it.

A short name like "SPS" or "ASA" matches unrelated database entries through their aliases (solanesyl diphosphate
synthase, aspirin). So before a short name is looked up it is expanded with the paper's own "long name (ABBR)"
pairs, and a hit found through a short name must fit the long name. A hit that does not fit is kept as a
suggestion; the element keeps its name and loses nothing (rule 1).
# Schwartz-Hearst trimmed from src/t2pw/pipeline/paper_lexicon.py at oq/integration: _best_long_form,
#   _valid_pair and abbreviation_pairs (the "long (SF)" and "SF (long)" patterns only; the ORCH-803 extensions
#   are left out). The idea of judging an abbreviation's hit by the paper's long name is from
#   src/t2pw/mapping/map_ids.py:7721-7800 (_paper_full_name, _apply_full_name).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional

from ..build.merge import GREEK

_PAREN = re.compile(r"\s\(([^()]*)\)")
_DASHES = {**dict.fromkeys(range(0x2010, 0x2016), "-"), 0x2212: "-"}
# Words that say what kind of protein it is but not which one; a fit needs more than these.
_WEAK = {"protein", "enzyme", "the", "of", "and", "a", "chloroplastic", "mitochondrial", "cytosolic", "plastidic",
         "peroxisomal", "putative", "probable", "like", "family", "subunit", "chain", "large", "small", "isoform",
         "soluble", "type"}
_GREEK = str.maketrans(GREEK)
_SAME = {"synthetase": "synthase", "oxoacyl": "ketoacyl"}


def _clean(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).translate(_DASHES).split())


def _best_long_form(short: str, long: str) -> Optional[str]:
    s, i = len(short) - 1, len(long) - 1
    while s >= 0:
        ch = short[s].lower()
        if not ch.isalnum():
            s -= 1
            continue
        while (i >= 0 and long[i].lower() != ch) or (s == 0 and i > 0 and long[i - 1].isalnum()):
            i -= 1
        if i < 0:
            return None
        i -= 1
        s -= 1
    return long[long.rfind(" ", 0, i + 1) + 1:]


def _valid_pair(short: str, long: str) -> Optional[str]:
    if len(short) < 2:
        return None
    best = _best_long_form(short, long)
    if best is None:
        return None
    long_words = len([t for t in re.split(r"[\s-]+", best) if t])
    short_chars = sum(1 for c in short if c.isalnum())
    if (len(best) < len(short) or f"{short} " in best or best.endswith(short)
            or long_words > short_chars * 2 or long_words > short_chars + 5 or short_chars > 10):
        return None
    return best


def pairs(text: str) -> list[tuple[str, str]]:
    """Every (short form, long form) written in ``text`` as "long form (SF)" or "SF (long form)"."""
    out: list[tuple[str, str]] = []
    text = " ".join(text.split())  # job 402: a heading or line break is not a word boundary the long form may cross
    for m in _PAREN.finditer(text):
        inner = m.group(1).split(", ")[0].split("; ")[0].strip()
        head = text[max(0, m.start() - 500):m.start()]
        cut = max(head.rfind(". "), head.rfind(", "), head.rfind("; "))
        long_cand = head[cut + 2:] if cut >= 0 else head
        if not inner or not long_cand.strip():
            continue
        short = inner
        if len(inner.split()) > 2 or len(inner) > len(long_cand):
            short = head.rsplit(" ", 1)[-1] if " " in head else head
            long_cand = inner
            if not any(c.isupper() for c in short):
                continue
        short = short.strip()
        if not short or not any(c.isalpha() for c in short) or not short[0].isalnum():
            continue
        long_cand = long_cand.strip()  # job 130: "BHB" abbreviates "β-hydroxybutyrate" only with the Greek letter spelled out
        found = [x for x in (_valid_pair(short, long_cand), _valid_pair(short, long_cand.translate(_GREEK))) if x]
        long = min(found, key=lambda x: len(x.split()), default=None)  # the fewest words; a tie keeps the paper's spelling
        if long:
            out.append((_clean(short), _clean(long.lstrip("("))))
    return out


def expansions(texts: Iterable[str]) -> dict[str, str]:
    """{short: long} over all papers. A short form the papers define two ways is left out (ambiguous)."""
    seen: dict[str, dict[str, None]] = {}  # in the order met: a set would change the pick from run to run
    for t in texts:
        for s, lf in pairs(t or ""):
            seen.setdefault(s, {})[lf] = None
    out = {}
    for s, longs in seen.items():
        keys = {_same_name(x) for x in longs}
        located = [x for x in longs if _locant(x)]
        if len(keys) == 1 and len({_locant(x) for x in located}) <= 1:  # "2-" and "3-" are two molecules
            out[s] = min(located or longs, key=len)  # the spelling with the locant says more; a tie: met first
    return out


def _locant(s: str) -> str:
    return re.match(r"\d*", key(s))[0]


def _same_name(s: str) -> str:
    """Job 402: two spellings of one name: "-ic acid" or "-ate", a plural "s", a leading locant ("1-pyrroline-5-carboxylic
    acid" and "pyrroline 5-carboxylate")."""
    return re.sub(r"^\d+|s$", "", re.sub(r"icacid$", "ate", key(s)))


def looks_abbrev(name: str) -> bool:
    """A short name: one token with a capital, of 5 characters or fewer, or of up to 10 with 2+ capitals ("AtPGDH1")."""
    n = (name or "").strip()
    if not n or " " in n or not any(c.isupper() for c in n):  # "urea", "heme", "iron" are words, not short forms
        return False
    if len(n) <= 5:
        return any(c.isalpha() for c in n)
    return len(n) <= 10 and sum(c.isupper() for c in n) >= 2


def key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _clean(s).casefold())


def _words(s: str) -> set[str]:
    s = _clean(s).casefold().replace("acyl carrier protein", "acp").replace("acyl-carrier-protein", "acp")
    out = set()
    for w in re.split(r"[^a-z0-9]+", s):
        if w and w not in _WEAK:
            out.add(_SAME.get(w, w))
    return out


def _distinct(w: str) -> bool:
    """A word that says which enzyme, not what kind: not a class word ending in -ase, not a bare number."""
    return len(w) > 2 and not w.endswith("ase") and not w.isdigit()


def fit(long: str, names: Iterable[Optional[str]]) -> float:
    """How much of ``long`` a database entry's names cover: the best share of the long name's words found in one
    name (0 to 1). "sucrose-phosphate synthase" against "Solanesyl diphosphate synthase 1" is 1/3. When the long
    name has a word that says which enzyme, a name that shares only class words ("synthase") scores 0, so
    "glutamine synthetase" does not fit "Glutamate synthase 1"."""
    want = _words(long)
    if not want:
        return 0.0
    need = {w for w in want if _distinct(w)}
    best = 0.0
    for n in names:
        if not n:
            continue
        got = want & _words(n)
        if need and not (got & need):
            continue
        best = max(best, len(got) / len(want))
    return best


FIT = 0.5
# Compound short forms papers use without defining them: the three-letter amino acid codes and a few common
# metabolites (Schwartz-Hearst cannot pair "glutathione (GSH)": glutathione has no S). Used for compounds only,
# after the paper's own definitions. Ambiguous forms (DHA, PA, G3P) are left out on purpose.
COMMON = {k: "L-" + v for k, v in {
    "Ala": "alanine", "Arg": "arginine", "Asn": "asparagine", "Asp": "aspartate", "Cys": "cysteine",
    "Gln": "glutamine", "Glu": "glutamate", "Gly": "glycine", "His": "histidine", "Ile": "isoleucine",
    "Leu": "leucine", "Lys": "lysine", "Met": "methionine", "Phe": "phenylalanine", "Pro": "proline",
    "Ser": "serine", "Thr": "threonine", "Trp": "tryptophan", "Tyr": "tyrosine", "Val": "valine"}.items()}
COMMON.update({"Gly": "glycine", "GSH": "glutathione", "GSSG": "glutathione disulfide", "PEP": "phosphoenolpyruvate",
               "OAA": "oxaloacetate", "GABA": "gamma-aminobutyric acid", "ABA": "abscisic acid",
               "IAA": "indole-3-acetic acid", "NO": "nitric oxide", "DHAP": "dihydroxyacetone phosphate",
               "RuBP": "D-ribulose 1,5-bisphosphate", "Glc": "glucose", "Fru": "fructose", "Suc": "sucrose",
               "Mg": "magnesium", "G6P": "glucose 6-phosphate", "F6P": "fructose 6-phosphate",
               "PRPP": "5-phospho-alpha-D-ribose 1-diphosphate", "3-PGA": "3-phosphoglycerate",
               "AsA": "L-ascorbate", "MDHA": "monodehydroascorbate"})


def expand(name: str, table: dict[str, str]) -> Optional[str]:
    """The paper's long name for a short name, matched as written (case counts: PPi is not PPI), then without a
    plural "s" ("FAs" -> "FA")."""
    if not looks_abbrev(name):
        return None
    if name in table:
        return table[name]
    if name.startswith("L-") and name[2:] in COMMON:  # "L-Trp" is "Trp"; never "D-"
        return COMMON[name[2:]]
    if name.endswith("s") and len(name) > 2 and name[:-1] in table:
        return table[name[:-1]]
    return None


SPECIES = re.compile(r"^(At|Os|Zm|Sl|Ph|Nt|Gm|Hv|Ta|Pt|Bn|Le|Mt|Vv)(?=[A-Z])")


def bare(name: str) -> str:
    """A short protein name without a two-letter species prefix: "AtPGDH1" -> "PGDH1"."""
    return SPECIES.sub("", name or "")
