"""Review round 1 test edits: drop the resolver (relaxed-fuzzy) test (F2); rules-alone, name-list, curated short-name,
carboxylate-only alpha (F3) and whole-name comma split (F4) tests."""
from pathlib import Path

P = Path("C:/t/vis18/tests/test_vis18_accurate_fallback.py")
s = P.read_text(encoding="utf-8")


def rep(o, n):
    global s
    assert s.count(o) == 1, o[:80]
    s = s.replace(o, n)


start = s.index("def _fuzzy_row(")
s = s[:start].rstrip() + "\n"
rep("from unittest.mock import patch\n\n", "\n")
rep("from test_map_ids import _make_resolver\n", "")
rep('''The SBML exporters refuse
the same compound (VIS-17 guard), and the PathBank resolver keeps candidate synonyms and confirms a relaxed fuzzy
match before mapping it."""''', '''The SBML exporters refuse
the same compound (VIS-17 guard). PathBank's synonyms come from ``data/pathbank_compound_names.json.gz`` (review round 1:
the candidates themselves are unchanged)."""''')
rep('''    assert compound_confirm.confirm_candidate({"name": "α-ketopantoate"}, {"name": "2-dehydropantoate"}) is None  # stored shape''',
    '''    assert compound_confirm.confirm_candidate({"name": "α-ketopantoate"}, {"name": "2-dehydropantoate"}) is None  # no id, no list''')
s += '''

def test_the_rules_alone_keep_the_option_b_cases(no_reviewed_rows) -> None:
    """Review round 1 (F1): with the reviewed rows disabled, PathBank's own synonyms (the name list) keep the right ids;
    only phosphoribosylamine (PathBank lists it only with its locant) needs its reviewed row."""
    why = {c[0]: compound_confirm.confirm_candidate(r := _amb(*c), r["mapping_meta"]["candidates"][0]) for c in OPTION_B}
    assert why["α-ketopantoate"] == "pathbank-synonym" and why["H2NTP"] == "pathbank-synonym"  # 2-ketopantoate, h2ntp
    assert why["strictosidine"] == "id:kegg" and why["phosphoribosylamine"] is None
    (nor,) = _written([_amb(*NOREUGENIN)])
    assert nor["id"] != 21430


def test_a_missing_name_list_fails_closed(no_reviewed_rows, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(compound_confirm, "NAMES_PATH", tmp_path / "missing.json.gz")
    compound_confirm.pathbank_names.cache_clear()
    try:
        (out,) = _written([_amb(*OPTION_B[0])])  # alpha-ketopantoate: only PathBank's synonym confirms it
        assert out["id"] != 40972
    finally:
        compound_confirm.pathbank_names.cache_clear()


@pytest.mark.parametrize("name, pid, full, short, kept", [
    ("aKG", 134, "Oxoglutaric acid", "aKG", True),  # curated row: VIS-13 keeps it (review round 1, F1)
    ("S1P", 188, "Sphingosine 1-phosphate", "S1P", True),  # curated
    ("G6P", 969, "Glucosamine 6-phosphate", "G6P", False),  # VIS-16 wrong_short_name, curated or not
    ("MK", 15980, "Melleolide K", "MK", False),  # a generated short name
])
def test_short_names_follow_the_vis13_keep_rule(no_reviewed_rows, monkeypatch, tmp_path, name, pid, full, short, kept) -> None:
    monkeypatch.setattr(compound_confirm, "NAMES_PATH", tmp_path / "missing.json.gz")  # the short-name rule alone
    compound_confirm.pathbank_names.cache_clear()
    try:
        why = compound_confirm.confirm_candidate({"name": name}, {"pathbank_compound_id": pid, "name": full, "short_name": short})
        assert (why == "short-name") is kept
    finally:
        compound_confirm.pathbank_names.cache_clear()


def test_alpha_is_c2_only_for_carboxylates() -> None:
    """Review round 1 (F3): alpha-glycerophosphate (glycerol 3-phosphate) is not 2-glycerophosphate."""
    cc = compound_confirm.confirm_candidate
    assert cc({"name": "alpha-ketoglutarate"}, {"name": "2-oxoglutarate"}) == "name"
    assert cc({"name": "alpha-glycerophosphate"}, {"name": "2-glycerophosphate"}) is None
    assert cc({"name": "2-glycerophosphate"}, {"name": "alpha-glycerophosphate"}) is None


def test_comma_split_synonyms_keep_only_whole_names() -> None:
    """Review round 1 (F4): a ", " list is split only when every part is a whole name."""
    split = compound_confirm.split_synonyms
    assert split("Ketopantoate, 2-ketopantoate") == ["Ketopantoate", "2-ketopantoate"]
    for whole in ("Butyric acid, 2-methyl-, (s)-", "L-threitol, 1, 4-bis(methanesulfonate)", "Benzoate, benzyl ester"):
        assert split(whole) == [whole]
    assert split("Benzoate, benzyl ester;Benzyl benzoate") == ["Benzoate, benzyl ester", "Benzyl benzoate"]
    cc = compound_confirm.confirm_candidate
    assert cc({"name": "butyrate"}, {"name": "(S)-2-methylbutanoate", "synonyms": "Butyric acid, 2-methyl-, (s)-"}) is None
    assert cc({"name": "benzoate"}, {"name": "Benzyl benzoate", "synonyms": "Benzoate, benzyl ester"}) is None
    assert cc({"name": "L-threitol"}, {"name": "Treosulfan", "synonyms": "L-threitol, 1, 4-bis(methanesulfonate)"}) is None
'''
P.write_text(s, encoding="utf-8")
print("ok")
