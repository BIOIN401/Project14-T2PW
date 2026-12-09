"""VIS-18: is a PathBank compound candidate CONFIRMED to be the compound a record names?

One decision, used by every route that turns an ambiguous mapping's candidate into a written compound id: the
``candidates[0]`` fallback in ``pwml/ir.py``, the PWML writer (which refuses a row's unconfirmed fallback id) and,
through the writer, both SBML exporters (``pwml/compound_id_guards.py``). A candidate is confirmed by any of:

- name: our name, either part of "long name (ABBR)", or one of our synonyms equals the candidate's name, a synonym it
  holds, or one of PathBank's own names for that id (``data/pathbank_compound_names.json.gz``, built by
  ``python -m t2pw.mapping.refresh_pathbank_names``), up to case, punctuation, Greek letters spelled out, one stereo
  descriptor only one side states, and "-ic acid" / "-ate"; for a carboxylic acid / carboxylate name also "alpha-" /
  "2-" and "keto" / "oxo"; a leading "p-" (para) / "4-"; PathBank's trailing "-P" / "-phosphate";
- the candidate's PathBank short name, under the writer's VIS-13/16 keep rule (``pathbank_short_names.json``: one of
  the row's own names, or a curated row; never ``wrong_short_name``): ``H+``, ``UDP``, ``aKG``;
- ids: a KEGG, ChEBI or HMDB id the record holds equals the candidate's id of that type;
- structure: the record's InChIKey equals the candidate's (protonation character aside);
- a reviewed row of ``data/compound_confirmations.json`` (``same``), only for the residue the rules cannot reach.
A reviewed ``different`` row refuses the candidate whatever else agrees (``menaquinone`` is a PathBank synonym of
menadione). A short name PathBank generated (``Clove 3``, ``MK``) never confirms. Nothing confirms -> no id.
Known limit (moved VIS-9 comparison): a stereo descriptor stated on one side only matches (serine -> D-serine)."""
from __future__ import annotations

import gzip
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
_NOT_A_CARBOXYLATE = re.compile(r"(phosphate|sulfate|sulphate|nitrate|carbonate|borate|silicate)$")
_ALPHA = re.compile(r"^(?:α|alpha)-")
_PARA = re.compile(r"^p-")  # lower-case only: "P-" is not para (and "m-" can mean meso, "o-"/"O-" an O-substituent)
_P_SUFFIX = re.compile(r"[- ]p$")


def _spellings(name: str) -> List[str]:
    """A name and its equivalent spellings: for a carboxylic acid / carboxylate name (not a phosphate, sulfate, ...
    ester) "alpha-X" / "2-X" (the alpha carbon of a carboxylic acid is C2) and "keto" / "oxo" (the same C=O group):
    alpha-ketopantoate = 2-ketopantoate = 2-oxopantoate, but alpha-glycerophosphate is not 2-glycerophosphate; a leading
    "p-" (para) / "4-": p-coumaroyl-CoA = 4-coumaroyl-CoA; PathBank's trailing "-P" / "-phosphate"."""
    text = name.strip()
    forms = {text, _PARA.sub("4-", text)}
    forms |= {_P_SUFFIX.sub("-phosphate", f.casefold()) for f in forms}
    low = text.casefold()
    if _ACID.search(low) and not _NOT_A_CARBOXYLATE.search(low):
        forms |= {_ALPHA.sub("2-", f.casefold()) for f in forms}
        forms |= {f.casefold().replace("keto", "oxo") for f in forms} | {f.casefold().replace("oxo", "keto") for f in forms}
    return sorted(forms)


def name_forms(name: str) -> List[str]:
    """Every ``prefix|key`` comparison form (``compound_name_parts``) of a name's spellings."""
    return sorted({"|".join(compound_name_parts(f)) for f in _spellings(name) if compound_name_parts(f)[1]})


def _forms_match(ours: List[str], theirs: set) -> bool:
    """``same_compound_name`` over comparison forms: equal keys, and a stereo descriptor only one side states."""
    by_key: Dict[str, set] = {}
    for t in theirs:
        p, _, k = t.partition("|")
        by_key.setdefault(k, set()).add(p)
    for o in ours:
        p, _, k = o.partition("|")
        if k and k in by_key and (not p or "" in by_key[k] or p in by_key[k]):
            return True
    return False


_WHOLE_NAME_BAD = re.compile(r"(-$|^[\d\s,']+$|^\(|\b(ester|salt|hydrate|anion|cation|ion|form|isomer)$)", re.IGNORECASE)


def split_synonyms(value: Any) -> List[str]:
    """PathBank synonyms: a list, or one string separated by ";" / "|". A row that uses ", " as its separator (no ";" or
    "|" at all) is split there only when every part is a whole name: no part is a bare locant ("1"), ends in "-"
    ("2-methyl-"), starts with "(" ("(s)-") or is a qualifier ("benzyl ester", "sodium salt"). "Butyric acid, 2-methyl-,
    (s)-" stays one name, so "butyrate" never confirms (S)-2-methylbutanoate."""
    items = value if isinstance(value, list) else [value] if isinstance(value, str) else []
    out: List[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        if re.search(r"[;|]", item):
            out.extend(re.split(r"[;|]", item))
            continue
        parts = [p.strip() for p in re.split(r",\s+", item)]
        out.extend(parts if len(parts) > 1 and not any(_WHOLE_NAME_BAD.search(p) for p in parts) else [item])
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
NAMES_PATH = PROJECT_ROOT / "data" / "pathbank_compound_names.json.gz"


@lru_cache(maxsize=1)
def _short_name_lists() -> Optional[Dict[str, frozenset]]:
    """VIS-13/16 ``data/pathbank_short_names.json``. None when missing or unreadable: no short name confirms."""
    try:
        data = json.loads(SHORT_NAMES_PATH.read_text(encoding="utf-8"))
        lists = {k: frozenset(int(i) for i in data[k]) for k in ("not_synonym", "curated", "wrong_short_name")}
        return lists if all(lists.values()) else None
    except Exception:  # noqa: BLE001
        return None


def _short_name_is_a_name(pid: int) -> bool:
    """The writer's VIS-13/16 keep rule for a short-name match: PathBank lists the short name among the row's own names
    (not ``not_synonym``: GTP, H+, UDP, CoA) or the row is drawn in PathBank's curated pathways (aKG -> oxoglutaric
    acid, S1P), and an eye review did not find it wrong (``wrong_short_name``: G6P, Glu, MAG)."""
    lists = _short_name_lists()
    if lists is None or pid in lists["wrong_short_name"]:
        return False
    return pid not in lists["not_synonym"] or pid in lists["curated"]


@lru_cache(maxsize=1)
def pathbank_names() -> Dict[str, List[str]]:
    """PathBank's own names (name + synonyms) per compound id, as comparison forms (``data/pathbank_compound_names.json.gz``,
    built by ``python -m t2pw.mapping.refresh_pathbank_names``). Missing or unreadable: empty, one warning (the
    candidate's own name still counts; fewer ids confirmed, never a wrong one)."""
    try:
        with gzip.open(NAMES_PATH, "rt", encoding="utf-8") as f:
            names = json.load(f)["names"]
        if names:
            return names
    except Exception:  # noqa: BLE001
        pass
    logging.getLogger(__name__).warning("VIS-18: %s missing, unreadable or empty: PathBank synonyms not used", NAMES_PATH.name)
    return {}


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
    meta = record.get("mapping_meta") if isinstance(record.get("mapping_meta"), dict) else {}
    query = meta.get("query") if isinstance(meta.get("query"), dict) else {}
    if isinstance(query.get("full_name"), str) and query["full_name"].strip():
        names.append(query["full_name"])  # VIS-19: the full name the paper gives an abbreviation is one of our names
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
    theirs = [candidate.get("name")] + split_synonyms(candidate.get("synonyms"))
    theirs_forms = {f for t in theirs if isinstance(t, str) and t.strip() for f in name_forms(t)}
    ours_forms = [f for o in ours for f in name_forms(o)]
    if _forms_match(ours_forms, theirs_forms):
        return "name"
    if pid and _forms_match(ours_forms, set(pathbank_names().get(str(pid), ()))):
        return "pathbank-synonym"
    short = candidate.get("short_name")
    if short and pid and _short_name_is_a_name(pid) and any(same_compound_name(o, short) for o in ours):
        return "short-name"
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


def abbreviation_strength(abbreviation: str, candidate: Dict[str, Any]) -> int:
    """VIS-19 review round 1 (F1): how strongly the abbreviation itself names the row. 2: its own name or a reviewed
    ``same`` row (NADPH 146, PPi 170): never changed by a full name. 1: a PathBank synonym, or its short name on a row
    PathBank's curated pathways draw (Pi 1104, ATP 414): kept unless the full name picks ONE other row (DHB is a synonym of
    22765 Treosulfan, "2,3-dihydroxybenzoate (DHB)" names another row). 0: a short-name hit on a non-curated row (SAM ->
    14804, MPT -> 282340): the full name may change or refuse it."""
    why = confirm_candidate({"name": abbreviation}, candidate)
    if why in ("name", "reviewed"):
        return 2
    if why == "pathbank-synonym":
        return 1
    pid = _to_int(candidate.get("pathbank_compound_id"))
    return 1 if why == "short-name" and pid in (_short_name_lists() or {}).get("curated", frozenset()) else 0


def _row_ids(c: Dict[str, Any]) -> set:
    ids = c.get("mapped_ids") if isinstance(c.get("mapped_ids"), dict) else {}
    # a PathBank id cell may hold several ids ("CHEBI:15414 67040", row 109175): each token with a digit is one id (a bare word such as CHEBI is none)
    return {(k, _plain_id(t)) for k in _ID_TYPES for t in re.split(r"[\s;,|]+", str(ids.get(k) or "")) if re.search(r"\d", _plain_id(t))}


def has_database_id(c: Dict[str, Any]) -> bool:
    """VIS-22: the candidate row carries a KEGG / ChEBI / HMDB id."""
    return bool(_row_ids(c))


def _words(value: Any) -> set:
    text = str(value or "").casefold()
    for letter, word in GREEK_LETTERS.items():
        text = text.replace(letter, word)
    return set(re.findall(r"[^\W_]+", text))


def full_name_related(full_name: str, candidate: Dict[str, Any]) -> bool:
    """OQ-14: the full name a paper gives an abbreviation and a candidate the abbreviation hit are the same compound seen
    two ways, not two compounds: one of the candidate's names (its name, its synonyms) holds all the words of the full
    name, or the full name holds all of its words, and those words include a whole word of 5 letters or more
    ("inorganic phosphate" holds "phosphate": Pi stays; "dihydroartemisinic acid" and "dehydroascorbic acid" share only
    "acid": DHAA goes; "artemisinin" is no word of "dihydroartemisinin (DHA)"). It is NOT a confirmation: it only lets a
    synonym hit that the full name does not contradict stay, where the full name names no row to take its place."""
    ours = _words(full_name)
    for name in [candidate.get("name")] + split_synonyms(candidate.get("synonyms")):
        theirs = _words(name)
        small = ours if len(ours) <= len(theirs) else theirs
        if small and (ours <= theirs or theirs <= ours) and any(len(w) >= 5 and w.isalpha() for w in small):
            return True
    return False


def full_name_choice(full_name: str, candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """VIS-19: the one PathBank candidate the full name ``full_name`` names, or None. Only candidates this module
    confirms for the full name count; a non-curated row that shares a KEGG / ChEBI id with a curated one drops out (its
    duplicate); the best is the one with database ids (KEGG / ChEBI / HMDB), then the one whose own name is the full
    name, then a row PathBank's curated pathways draw. A tie at the top is no choice. "glucose":
    77 D-Glucose (ids, its own name) over the id-less duplicate rows 'Glucose' / 'glucose' and over beta-D-glucose
    (PathBank synonym only); "Molybdenum cofactor": 44506 over 1491 Molybdopterin (PathBank synonym only)."""
    record = {"name": full_name}
    curated = (_short_name_lists() or {}).get("curated", frozenset())
    by_id: Dict[int, Dict[str, Any]] = {}
    for c in candidates:
        pid = _to_int(c.get("pathbank_compound_id")) if isinstance(c, dict) else None
        if pid and pid not in by_id and confirm_candidate(record, c):
            by_id[pid] = c

    def shared(pid: int) -> set:
        return {x for x in _row_ids(by_id[pid]) if x[0] in ("kegg", "chebi")}

    # Review round 1 (F4): a non-curated row sharing a KEGG / ChEBI id with a curated one is that row's duplicate
    # (104603 "Dimethylallyl diphosphate " / 874; 109175 S-Adenosyl-L-methionine / 921): the curated row stands for both.
    for pid in [p for p in by_id if p not in curated]:
        if any(q in curated and shared(pid) & shared(q) for q in by_id):
            del by_id[pid]

    def rank(pid: int) -> Tuple[bool, bool, bool]:
        c = by_id[pid]
        ids = c.get("mapped_ids") if isinstance(c.get("mapped_ids"), dict) else {}
        return (any(_plain_id(ids.get(k)) for k in _ID_TYPES), same_compound_name(full_name, c.get("name")), pid in curated)

    if not by_id:
        return None
    best = max(rank(p) for p in by_id)
    top = [p for p in by_id if rank(p) == best]
    return by_id[top[0]] if len(top) == 1 else None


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
