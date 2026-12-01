"""VIS-19 edit 5: only an abbreviation-shaped name is expanded (remap replay: "pantethine" was read as an abbreviation of
"pantetheine", a different compound); reviewed row: "molybdenum cofactor" is not PathBank 44506 (molybdopterin's data)."""
import json
from pathlib import Path
p = Path("C:/t/vis19/src/t2pw/mapping/map_ids.py")
s = p.read_text(encoding="utf-8")
reps = [
("""    adenylated yielding adenylated MPT"), a cut-off one (")-2-succinyl-..."), over 6 words, or no lower-case word in it
    ("CoA-SH").\"\"\"
    if lexicon is None:
        return \"\"""",
"""    adenylated yielding adenylated MPT"), a cut-off one (")-2-succinyl-..."), over 6 words, or no lower-case word in it
    ("CoA-SH"). Only an abbreviation-shaped ``name`` is expanded (4 characters at most, or a capital or digit after its
    first character: Glu, Moco, cPMP, alpha-KG, ManNAc): Schwartz-Hearst also pairs words ("pantetheine (pantethine)"
    would make pantethine, a different compound, read as pantetheine).\"\"\"
    if lexicon is None or (len(name.strip()) > 4 and not re.search(r"[A-Z0-9]", name.strip()[1:])):
        return \"\""""),
]
for old, new in reps:
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8", newline="\n")
c = Path("C:/t/vis19/data/compound_confirmations.json")
d = json.loads(c.read_text(encoding="utf-8"))
d["rows"].append({
    "name": "molybdenum cofactor",
    "pathbank_compound_id": 44506,
    "pathbank_name": "molybdenum cofactor",
    "verdict": "different",
    "reason": "VIS-19 eye audit: PathBank row 44506 is named 'molybdenum cofactor' but carries molybdopterin's structure "
              "(InChIKey VUKICSJFFDCESC-UHFFFAOYSA-L, the same as 1491 Molybdopterin) and ChEBI 2137, not the Mo-bound "
              "cofactor; its ids cannot be confirmed as Moco. The remap A/B (corpus 11 / 118) would otherwise change Moco "
              "from 1491 to 44506, a doubtful-to-doubtful change (orchestrator ruling 6)."})
d["description"] += " VIS-19 added one 'different' row (molybdenum cofactor -> 44506) from its gain eye audit."
c.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
t = Path("C:/t/vis19/tests/test_vis19_full_name_match.py")
u = t.read_text(encoding="utf-8")
old = "def test_full_name_choice_ranks_ids_then_own_name() -> None:"
new = '''def test_only_an_abbreviation_shaped_name_is_expanded() -> None:
    """Remap replay, coenzyme A paper: "pantethine" (a word, and a different compound) was read as short for
    "pantetheine". Only an abbreviation-shaped name is expanded."""
    lex = PaperLexicon("CoaA phosphorylates pantetheine (pantethine) and glucose (Glu) is taken up; molybdenum cofactor (Moco).")
    assert map_ids._paper_full_name("pantethine", lex) == ""
    assert map_ids._paper_full_name("Glu", lex) == "glucose" and map_ids._paper_full_name("Moco", lex) == "molybdenum cofactor"


def test_full_name_choice_ranks_ids_then_own_name() -> None:'''
assert u.count(old) == 1
t.write_text(u.replace(old, new), encoding="utf-8", newline="\n")
print("ok")
