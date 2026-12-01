"""VIS-18: is a PathBank compound candidate CONFIRMED to be the compound a record names?

One decision, used by every route that turns a mapping candidate into a written compound id: the ambiguous-mapping
fallback (``pwml/ir.py`` and the writer, which refuses a stored row's unconfirmed fallback id), the PathBank resolver
(``PathBankDbResolver.map_compound`` maps a relaxed fuzzy match only when confirmed, with the row's PathBank synonyms
held locally; candidates do not carry them) and, through the writer, the SBML exporters (``pwml/compound_id_guards.py``). A candidate is confirmed by any of:

- name: our name, either part of "long name (ABBR)", or one of our synonyms equals the candidate's name or one of its
  PathBank synonyms, up to case, punctuation, Greek letters spelled out, one stereo descriptor only one side states, and
  "-ic acid" / "-ate"; for an acid name also "alpha-" / "2-" (the alpha carbon of an acid is C2) and "keto" / "oxo";
  a leading "p-" (para) / "4-"; PathBank's trailing "-P" / "-phosphate";
- ids: a KEGG, ChEBI or HMDB id the record holds equals the candidate's id of that type;
- structure: the record's InChIKey equals the candidate's (protonation character aside);
- the candidate's PathBank short name, when PathBank also lists it among the row's own names (VIS-13's
  ``pathbank_short_names.json``: not ``not_synonym`` / ``owned`` / ``wrong_short_name``): ``UDP``, ``H+``, ``CoA``;
- a reviewed row of ``data/compound_confirmations.json`` (``same``), only for what the rules cannot reach.
A reviewed ``different`` row refuses the candidate whatever else agrees (``menaquinone`` is a PathBank synonym of
menadione). A short name PathBank generated (``Clove 3``, ``MK``) never confirms. Nothing confirms -> no id."""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from t2pw.paths import PROJECT_ROOT

GREEK_LETTERS = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ω": "omega"}
STEREO_PREFIX = re.compile(r"^(l|d|\(r\)|\(s\)|\(e\)|\(z\)|\(\+\)|\(-\))-")
CONFIRMATIONS_PATH = PROJECT_ROOT / "data" / "compound_confirmations.json"
_ID_TYPES = ("kegg", "chebi", "hmdb")
_RECORD_ID_FIELDS = {"kegg": ("kegg_id",), "chebi": ("chebi_id",), "hmdb": ("hmdb_id",)}


def compound_name_parts(value: Any) -> Tuple[str, str]:
    """(leading stereo descriptor, comparison key) of a compound name. Greek letters are spelled out (alpha, beta, ...),
    so beta-alanine never reads as alanine; one leading L- / D- / (R)- / (S)- / (E)- / (Z)- is split off; a trailing
    "ic acid" reads as "ate"; punctuation and spaces drop, letters of any script stay."""
    text = str(value or "").casefold().strip()
    for letter, word in GREEK_LETTERS.items():
        text = text.replace(letter, word)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    match = STEREO_PREFIX.match(text)
    prefix = match.group(1) if match else ""
    text = re.sub(r"ic acid$", "ate", text[match.end():] if match else text)
    return prefix, re.sub(r"[\W_]+", "", text)


def same_compound_name(ours: Any, theirs: Any) -> bool:
    """Same name up to case, punctuation, acid / -ate and a stereo descriptor only ONE side states (serine vs L-Serine);
    two different descriptors (D- vs L-, (S)- vs (R)-) never match."""
    (p1, k1), (p2, k2) = compound_name_parts(ours), compound_name_parts(theirs)
    return bool(k1) and k1 == k2 and (not p1 or not p2 or p1 == p2)


def name_variants(value: Any) -> List[str]:
    """The name, and for "long name (ABBR)" both parts."""
    text = str(value or "").strip()
    match = re.match(r"^(.*?)\s*\(([^()]*)\)$", text)
    return [v for v in ([text] + ([match.group(1), match.group(2)] if match else [])) if v.strip()]


_ACID = re.compile(r"(ate|ic acid)$")
_ALPHA = re.compile(r"^(?:α|alpha)-")
_PARA = re.compile(r"^p-")  # lower-case only: "P-" is not para (and "m-" can mean meso, "o-"/"O-" an O-substituent)
_P_SUFFIX = re.compile(r"[- ]p$")


def _spellings(name: str) -> List[str]:
    """A name and its equivalent spellings: for an acid name "alpha-X" / "2-X" (the alpha carbon of a carboxylic acid is
    C2) and "keto" / "oxo" (the same C=O group): alpha-ketopantoate = 2-ketopantoate = 2-oxopantoate; a leading "p-"
    (para) / "4-": p-coumaroyl-CoA = 4-coumaroyl-CoA; PathBank's trailing "-P" / "-phosphate"."""
    text = name.strip()
    forms = {text, _PARA.sub("4-", text)}
    forms |= {_P_SUFFIX.sub("-phosphate", f.casefold()) for f in forms}
    if _ACID.search(text.casefold()):
        forms |= {_ALPHA.sub("2-", f.casefold()) for f in forms}
        forms |= {f.casefold().replace("keto", "oxo") for f in forms} | {f.casefold().replace("oxo", "keto") for f in forms}
    return sorted(forms)


def _split_names(value: Any) -> List[str]:
    """PathBank synonyms: a list, or one string separated by ";" / "|" (some rows use ", ")."""
    items = value if isinstance(value, list) else [value] if isinstance(value, str) else []
    out: List[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        for part in re.split(r"[;|]", item):
            out.append(part)
            out.extend(re.split(r",\s+", part) if ", " in part else [])
    return [s.strip() for s in out if s and s.strip()]


def _plain_id(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").casefold().replace("chebi:", ""))


def _record_ids(record: Dict[str, Any]) -> Dict[str, set]:
    mapped = record.get("mapped_ids") if isinstance(record.get("mapped_ids"), dict) else {}
    out: Dict[str, set] = {}
    for kind in _ID_TYPES:
        values = [record.get(f) for f in _RECORD_ID_FIELDS[kind]] + [mapped.get(kind)]
        out[kind] = {_plain_id(v) for v in values if _plain_id(v)}
    return out


def _inchikey(value: Any) -> str:
    """Skeleton and stereo blocks of an InChIKey (the last character, protonation, aside)."""
    text = str(value or "").strip().upper()
    return text[:25] if re.match(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$", text) else ""


SHORT_NAMES_PATH = PROJECT_ROOT / "data" / "pathbank_short_names.json"


@lru_cache(maxsize=1)
def _short_name_is_a_name() -> Optional[frozenset]:
    """PathBank ids whose short name is NOT one of the row's own names / synonyms, or names another compound, or an eye
    review found wrong (VIS-13/16 ``data/pathbank_short_names.json``: not_synonym | owned | wrong_short_name). Any other
    row's short name is one of its PathBank names. None when missing or unreadable: no short name confirms."""
    try:
        data = json.loads(SHORT_NAMES_PATH.read_text(encoding="utf-8"))
        bad = frozenset(int(i) for k in ("not_synonym", "owned", "wrong_short_name") for i in data[k])
        return bad if data["not_synonym"] and data["wrong_short_name"] else None
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=1)
def known_confirmations() -> Dict[Tuple[str, int], Dict[str, Any]]:
    """``data/compound_confirmations.json``: reviewed (our name, PathBank id) pairs, ``verdict`` ``same`` or
    ``different``, each with its ``reason``. Missing or unreadable: no reviewed row applies (only the rules decide)."""
    try:
        rows = json.loads(CONFIRMATIONS_PATH.read_text(encoding="utf-8"))["rows"]
        return {(compound_name_parts(r["name"])[1], int(r["pathbank_compound_id"])): r for r in rows
                if r.get("verdict") in ("same", "different") and str(r.get("reason") or "").strip()}
    except Exception:  # noqa: BLE001 - without the reviewed rows the rules alone decide (fewer ids, never a wrong one)
        logging.getLogger(__name__).warning("VIS-18: %s missing or unreadable: no reviewed confirmation applies", CONFIRMATIONS_PATH.name)
        return {}


def _ours(record: Dict[str, Any]) -> List[str]:
    names = [v for v in name_variants(record.get("name"))]
    names += [s for s in record.get("synonyms") or [] if isinstance(s, str) and s.strip()]
    return names


def confirm_candidate(record: Dict[str, Any], candidate: Dict[str, Any]) -> Optional[str]:
    """Why ``candidate`` (a PathBank compound candidate: ``pathbank_compound_id``, ``name``, optional ``synonyms``,
    ``mapped_ids``, ``moldb_inchikey``) is the compound ``record`` (a payload row or IR record) names, or None."""
    if not isinstance(record, dict) or not isinstance(candidate, dict):
        return None
    try:
        pid = int(candidate.get("pathbank_compound_id") or candidate.get("id") or 0)
    except (TypeError, ValueError):
        pid = 0
    ours = _ours(record)
    reviewed = [known_confirmations().get((compound_name_parts(o)[1], pid)) for o in ours]
    if any(r and r["verdict"] == "different" for r in reviewed):
        return None
    theirs = [candidate.get("name")] + _split_names(candidate.get("synonyms"))
    theirs = {f for t in theirs if isinstance(t, str) and t.strip() for f in _spellings(t)}
    if any(same_compound_name(f, t) for o in ours for f in _spellings(o) for t in theirs):
        return "name"
    short = candidate.get("short_name")
    not_a_name = _short_name_is_a_name()
    if short and pid and not_a_name is not None and pid not in not_a_name and any(
            same_compound_name(o, short) for o in ours):
        return "short-name-synonym"  # PathBank lists this short name among the row's own names (UDP, H+, CoA)
    held = _record_ids(record)
    cand_ids = candidate.get("mapped_ids") if isinstance(candidate.get("mapped_ids"), dict) else {}
    for kind in _ID_TYPES:
        if _plain_id(cand_ids.get(kind)) and _plain_id(cand_ids.get(kind)) in held[kind]:
            return "id:" + kind
    ours_key = _inchikey(record.get("moldb_inchikey") or record.get("inchikey"))
    if ours_key and ours_key == _inchikey(candidate.get("moldb_inchikey") or candidate.get("inchikey")):
        return "inchikey"
    if any(r and r["verdict"] == "same" for r in reviewed):
        return "reviewed"
    return None


def _to_int(value: Any) -> Optional[int]:
    try:
        return int(float(str(value).strip())) if value not in (None, "") and not isinstance(value, bool) else None
    except (TypeError, ValueError):
        return None


def fallback_candidate(record: Dict[str, Any], pid: Optional[int]) -> Optional[Dict[str, Any]]:
    """The candidate a record's PathBank id ``pid`` was taken from when it came from the ambiguous-mapping fallback (the
    mapping did not stamp it: resolution not ``matched``, no mapped id; ``pid`` is the top candidate's); else None. Ids
    the mapping stamped, or a database row the resolver admitted, are not fallback ids."""
    if not pid:
        return None
    meta = record.get("mapping_meta") if isinstance(record.get("mapping_meta"), dict) else {}
    cands = [c for c in meta.get("candidates") or [] if isinstance(c, dict)]
    if not cands or _to_int(cands[0].get("pathbank_compound_id")) != pid:
        return None
    resolution = meta.get("resolution") if isinstance(meta.get("resolution"), dict) else {}
    if resolution.get("status") == "matched" or meta.get("status") == "mapped" or _to_int(meta.get("pathbank_compound_id")) == pid:
        return None
    db_row = record.get("db_row") if isinstance(record.get("db_row"), dict) else {}
    if _to_int(db_row.get("id")) == pid:
        return None
    return cands[0]


def unconfirmed_fallback_candidate(record: Dict[str, Any], pid: Optional[int]) -> Optional[Dict[str, Any]]:
    """The fallback candidate behind ``pid`` (``fallback_candidate``) when nothing confirms it, else None."""
    cand = fallback_candidate(record, pid)
    return cand if cand is not None and not confirm_candidate(record, cand) else None
