"""VIS-18 writer edit: name helpers come from mapping/compound_confirm.py (moved verbatim); one refusal function
(_refused_pathbank_rows) = VIS-13/16 short-name rule + VIS-18 unconfirmed ambiguous-fallback id."""
from pathlib import Path

P = Path("C:/t/vis18/src/t2pw/pwml/writer.py")
s = P.read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)


rep('''_PWC_ID_SKIP_PATH = PROJECT_ROOT / "data" / "pwc_id_skip.json"
_GREEK_LETTERS = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon",
                  "ω": "omega"}
_STEREO_PREFIX = re.compile(r"^(l|d|\\(r\\)|\\(s\\)|\\(e\\)|\\(z\\)|\\(\\+\\)|\\(-\\))-")
''', '''_PWC_ID_SKIP_PATH = PROJECT_ROOT / "data" / "pwc_id_skip.json"
''')

rep('''def _compound_name_parts(value: Any) -> Tuple[str, str]:
    """(leading stereo descriptor, comparison key) of a compound name. Greek letters are spelled out (alpha, beta, ...),
    so beta-alanine never reads as alanine; one leading L- / D- / (R)- / (S)- / (E)- / (Z)- is split off; a trailing
    "ic acid" reads as "ate"; punctuation and spaces drop, letters of any script stay."""
    text = str(value or "").casefold().strip()
    for letter, word in _GREEK_LETTERS.items():
        text = text.replace(letter, word)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    match = _STEREO_PREFIX.match(text)
    prefix = match.group(1) if match else ""
    text = re.sub(r"ic acid$", "ate", text[match.end():] if match else text)
    return prefix, re.sub(r"[\\W_]+", "", text)


def _same_compound_name(ours: Any, theirs: Any) -> bool:
    """Same name up to case, punctuation, acid / -ate and a stereo descriptor only ONE side states (serine vs L-Serine);
    two different descriptors (D- vs L-, (S)- vs (R)-) never match."""
    (p1, k1), (p2, k2) = _compound_name_parts(ours), _compound_name_parts(theirs)
    return bool(k1) and k1 == k2 and (not p1 or not p2 or p1 == p2)


''', '')

rep('''def _name_variants(value: Any) -> List[str]:
    """The name, and for "long name (ABBR)" both parts."""
    text = str(value or "").strip()
    match = re.match(r"^(.*?)\\s*\\(([^()]*)\\)$", text)
    return [v for v in ([text] + ([match.group(1), match.group(2)] if match else [])) if v.strip()]


''', '')

rep('''from t2pw.paths import PROJECT_ROOT
''', '''from t2pw.mapping.compound_confirm import (  # VIS-18: one name comparison for the writer and the confirmation step
    GREEK_LETTERS as _GREEK_LETTERS,
    compound_name_parts as _compound_name_parts,
    name_variants as _name_variants,
    same_compound_name as _same_compound_name,
    unconfirmed_fallback_candidate,
)
from t2pw.paths import PROJECT_ROOT
''')

rep('''def _greek_spelled(value: Any) -> str:''', '''def _refused_pathbank_rows(record: Dict[str, Any], db_row: Dict[str, Any], pid: Optional[int]) -> Optional[List[Dict[str, Any]]]:
    """The PathBank compound id ``pid`` a record carries is not written when it was matched on a short name that means
    another compound (VIS-13/16, ``_short_name_only_pathbank_match``) or, VIS-18, when it is the top candidate of a
    mapping that ended ambiguous and nothing confirms the candidate is the record's compound
    (``compound_confirm.unconfirmed_fallback_candidate``: ``noreugenin`` -> Isobiflorin). Returns the held rows (their
    ids are the wrong compound's), else None. Shared with the SBML exporters (``compound_id_guards``)."""
    rows = _short_name_only_pathbank_match(record, db_row, pid)
    if rows is None and pid is not None and unconfirmed_fallback_candidate(record, pid) is not None:
        rows = _held_pathbank_rows(record, db_row, pid)
    return rows


def _greek_spelled(value: Any) -> str:''')

rep('''            rows = _short_name_only_pathbank_match(record, held_row, db_id)
            if rows is not None:
                unconfirmed[index] = rows''', '''            rows = _refused_pathbank_rows(record, held_row, db_id)
            if rows is not None:
                unconfirmed[index] = rows''')

rep('''        # VIS-13: a PathBank id matched on its short name only is not written (nor the ids that came with it). Its
        # record takes a local id AFTER every other compound's, so no other compound's id moves.''',
    '''        # VIS-13: a PathBank id matched on its short name only is not written (nor the ids that came with it). Its
        # record takes a local id AFTER every other compound's, so no other compound's id moves. VIS-18: the same for an
        # ambiguous mapping's top candidate that nothing confirms.''')
P.write_text(s, encoding="utf-8")
print("ok")
