"""Revert the exact-name SELECT (recorded DB fixtures key on the SQL); add the short-name-synonym rule; drop the two
reviewed rows it covers (UDP, CoA) after measurement."""
from pathlib import Path
P = Path("C:/t/vis18/src/t2pw/mapping/map_ids.py")
s = P.read_text(encoding="utf-8")
old = '''                "biocyc_id, chemspider_id, drugbank_id, synonyms "
                "FROM compounds "
                "WHERE LOWER(name)=LOWER(%s) OR LOWER(short_name)=LOWER(%s) "'''
new = '''                "biocyc_id, chemspider_id, drugbank_id "
                "FROM compounds "
                "WHERE LOWER(name)=LOWER(%s) OR LOWER(short_name)=LOWER(%s) "'''
assert s.count(old) == 1; s = s.replace(old, new); P.write_text(s, encoding="utf-8")

P = Path("C:/t/vis18/src/t2pw/mapping/compound_confirm.py")
s = P.read_text(encoding="utf-8")
old = '''@lru_cache(maxsize=1)
def known_confirmations()'''
new = '''SHORT_NAMES_PATH = PROJECT_ROOT / "data" / "pathbank_short_names.json"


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
def known_confirmations()'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''    held = _record_ids(record)
    cand_ids ='''
new = '''    short = candidate.get("short_name")
    not_a_name = _short_name_is_a_name()
    if short and pid and not_a_name is not None and pid not in not_a_name and any(
            same_compound_name(o, short) for o in ours):
        return "short-name-synonym"  # PathBank lists this short name among the row's own names (UDP, H+, CoA)
    held = _record_ids(record)
    cand_ids ='''
assert s.count(old) == 1; s = s.replace(old, new)
s = s.replace('''- a reviewed row of ``data/compound_confirmations.json`` (``same``), only for what the rules cannot reach.''',
 '''- the candidate's PathBank short name, when PathBank also lists it among the row's own names (VIS-13's
  ``pathbank_short_names.json``: not ``not_synonym`` / ``owned`` / ``wrong_short_name``): ``UDP``, ``H+``, ``CoA``;
- a reviewed row of ``data/compound_confirmations.json`` (``same``), only for what the rules cannot reach.''')
s = s.replace('''menadione). Short names never confirm (PathBank generates them: ``Clove 3``, ``MK``). Nothing confirms -> no id."""''',
 '''menadione). A short name PathBank generated (``Clove 3``, ``MK``) never confirms. Nothing confirms -> no id."""''')
P.write_text(s, encoding="utf-8")
print("ok")
