"""VIS-18 ir.py edit: the ambiguous-mapping fallback takes a compound candidate only when confirmed."""
from pathlib import Path
P = Path("C:/t/vis18/src/t2pw/pwml/ir.py")
s = P.read_text(encoding="utf-8")
old = '''    candidates = _safe_list(meta.get("candidates"))
    if candidates and isinstance(candidates[0], dict):
        top = candidates[0]
        for key in keys:
            if key in top and top.get(key) not in (None, ""):
                return top.get(key)
    return None


def _db_id('''
new = '''    candidates = _safe_list(meta.get("candidates"))
    if candidates and isinstance(candidates[0], dict):
        top = candidates[0]
        # VIS-18: a PathBank compound candidate of a mapping that ended ambiguous is taken only when confirmed to be
        # this row's compound (name / synonym, ids, InChIKey, reviewed row); else nothing (no id beats a wrong id).
        if "pathbank_compound_id" in top and not confirm_candidate(row, top):
            return None
        for key in keys:
            if key in top and top.get(key) not in (None, ""):
                return top.get(key)
    return None


def _db_id('''
assert s.count(old) == 1
s = s.replace(old, new)
old2 = "from t2pw.pipeline.name_keys import reference_key\n"
assert s.count(old2) == 1
s = s.replace(old2, old2 + "from t2pw.mapping.compound_confirm import confirm_candidate\n")
P.write_text(s, encoding="utf-8")
print("ok")
