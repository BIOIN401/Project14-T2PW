"""compound_confirm: one symmetric spelling set (acid alpha/2 + keto/oxo, para p-/4-, trailing -P = phosphate)."""
from pathlib import Path
P = Path("C:/t/vis18/src/t2pw/mapping/compound_confirm.py")
s = P.read_text(encoding="utf-8")
old = s[s.index('_ACID = re.compile'):s.index('def _split_names')]
new = '''_ACID = re.compile(r"(ate|ic acid)$")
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


'''
s = s.replace(old, new)
old2 = '''    theirs = [candidate.get("name")] + _split_names(candidate.get("synonyms"))
    theirs = [t for t in theirs if isinstance(t, str) and t.strip()]
    for o in ours:
        for spelling in [o] + _acid_spellings(o):
            if any(same_compound_name(spelling, t) for t in theirs):
                return "name"
'''
new2 = '''    theirs = [candidate.get("name")] + _split_names(candidate.get("synonyms"))
    theirs = {f for t in theirs if isinstance(t, str) and t.strip() for f in _spellings(t)}
    if any(same_compound_name(f, t) for o in ours for f in _spellings(o) for t in theirs):
        return "name"
'''
assert s.count(old2) == 1
s = s.replace(old2, new2)
P.write_text(s, encoding="utf-8")
print("ok")
