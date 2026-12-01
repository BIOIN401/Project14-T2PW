"""Review round 1 (F1, F3, F4): PathBank's names from a data list at confirm time; alpha/keto rules only for carboxylate
stems; comma-split synonyms only when every part is a whole name; short-name rule with VIS-13's curated exception."""
from pathlib import Path

P = Path("C:/t/vis18/src/t2pw/mapping/compound_confirm.py")
s = P.read_text(encoding="utf-8")


def rep(o, n):
    global s
    assert s.count(o) == 1, o[:80]
    s = s.replace(o, n)


start = s.index('_ACID = re.compile(r"(ate|ic acid)$")')
end = s.index('def _plain_id(value: Any) -> str:')
s = s[:start] + '''_ACID = re.compile(r"(ate|ic acid)$")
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


_WHOLE_NAME_BAD = re.compile(r"(-$|^[\\d\\s,']+$|^\\(|\\b(ester|salt|hydrate|anion|cation|ion|form|isomer)$)", re.IGNORECASE)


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
        parts = [p.strip() for p in re.split(r",\\s+", item)]
        out.extend(parts if len(parts) > 1 and not any(_WHOLE_NAME_BAD.search(p) for p in parts) else [item])
    return [s.strip() for s in out if s and s.strip()]


''' + s[end:]

rep('''SHORT_NAMES_PATH = PROJECT_ROOT / "data" / "pathbank_short_names.json"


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
''', '''SHORT_NAMES_PATH = PROJECT_ROOT / "data" / "pathbank_short_names.json"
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
''')

rep('''    theirs = [candidate.get("name")] + _split_names(candidate.get("synonyms"))
    theirs = {f for t in theirs if isinstance(t, str) and t.strip() for f in _spellings(t)}
    if any(same_compound_name(f, t) for o in ours for f in _spellings(o) for t in theirs):
        return "name"
    short = candidate.get("short_name")
    not_a_name = _short_name_is_a_name()
    if short and pid and not_a_name is not None and pid not in not_a_name and any(
            same_compound_name(o, short) for o in ours):
        return "short-name-synonym"  # PathBank lists this short name among the row's own names (UDP, H+, CoA)''',
    '''    theirs = [candidate.get("name")] + split_synonyms(candidate.get("synonyms"))
    theirs_forms = {f for t in theirs if isinstance(t, str) and t.strip() for f in name_forms(t)}
    ours_forms = [f for o in ours for f in name_forms(o)]
    if _forms_match(ours_forms, theirs_forms):
        return "name"
    if pid and _forms_match(ours_forms, set(pathbank_names().get(str(pid), ()))):
        return "pathbank-synonym"
    short = candidate.get("short_name")
    if short and pid and _short_name_is_a_name(pid) and any(same_compound_name(o, short) for o in ours):
        return "short-name"''')
rep("import json\nimport logging", "import gzip\nimport json\nimport logging")
P.write_text(s, encoding="utf-8")
print("ok")
