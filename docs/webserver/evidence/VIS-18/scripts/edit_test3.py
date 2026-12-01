"""Test edits for the local-synonym design (candidates unchanged) and the short-name-synonym rule."""
from pathlib import Path
P = Path("C:/t/vis18/tests/test_vis18_accurate_fallback.py")
s = P.read_text(encoding="utf-8")


def rep(o, n):
    global s
    assert s.count(o) == 1, o[:70]
    s = s.replace(o, n)


rep('''def _amb(name: str, pid: int, cand_name: str, cand_ids: dict | None = None, rec_ids: dict | None = None,
         cand_syn: list | None = None, key: str = "cmp_1", row_id: bool = True) -> dict:''',
    '''def _amb(name: str, pid: int, cand_name: str, cand_ids: dict | None = None, rec_ids: dict | None = None,
         short: str = "Clove 3", cand_syn: list | None = None, key: str = "cmp_1", row_id: bool = True) -> dict:''')
rep('''    cand = {"pathbank_compound_id": pid, "name": cand_name, "short_name": "Clove 3", "score": 0.35,''',
    '''    cand = {"pathbank_compound_id": pid, "name": cand_name, "short_name": short, "score": 0.35,''')
rep('''                   chosen_rule="legacy_pathwhiz_id_unverified", short_name="Clove 3")''',
    '''                   chosen_rule="legacy_pathwhiz_id_unverified", short_name=short)''')
rep('''    ("UDP", 201, "Uridine 5'-diphosphate", {"kegg": "C00015", "hmdb": "HMDB0000295"}, {}),  # reviewed
    ("CoA", 1099, "Coenzyme A", {"kegg": "C00010", "hmdb": "HMDB0001423"}, {}),  # reviewed (corpus 75, SBML only)''',
    '''    ("UDP", 201, "Uridine 5'-diphosphate", {"kegg": "C00015", "hmdb": "HMDB0000295"}, {}, "UDP"),  # short name = a synonym
    ("CoA", 1099, "Coenzyme A", {"kegg": "C00010", "hmdb": "HMDB0001423"}, {}, "CoA"),  # same (corpus 75, SBML only)
    ("H+", 40034, "Hydrogen Ion", {"kegg": "C00080", "hmdb": "HMDB0059597"}, {}, "H+"),  # same (ORCH-768 sour-taste leg)''')
rep('''    ("hexadecenal", 16618, "Phytal", {"hmdb": "HMDB0035654"}, {"kegg": "C06123", "chebi": "17585"}),  # corpus 115
]''', '''    ("hexadecenal", 16618, "Phytal", {"hmdb": "HMDB0035654"}, {"kegg": "C06123", "chebi": "17585"}),  # corpus 115
    ("MK", 15980, "Melleolide K", {"hmdb": "HMDB0035001"}, {}, "MK"),  # a generated short name never confirms
]''')
rep('''def test_new_run_candidates_confirm_by_pathbank_synonyms(no_reviewed_rows) -> None:
    """Without the reviewed rows, the rules alone: a candidate that holds PathBank's synonyms (as the resolver now keeps
    them) confirms alpha-ketopantoate ("2-ketopantoate": alpha = C2), H2NTP ("h2ntp"), UDP ("Udp")."""''',
    '''def test_pathbank_synonyms_confirm_when_held(no_reviewed_rows) -> None:
    """Without the reviewed rows, the rules alone: PathBank's synonyms (the resolver holds them while it decides a
    relaxed fuzzy match) confirm alpha-ketopantoate ("2-ketopantoate": alpha = C2), H2NTP ("h2ntp"), UDP ("Udp")."""''')
rep('''    assert 0.74 <= res["candidates"][0]["score"] < 0.9
    assert res["status"] != "mapped" and res["candidates"][0]["synonyms"] == ["CoA disulfide", "CoASSCoA"]''',
    '''    assert 0.74 <= res["candidates"][0]["score"] < 0.9
    assert res["status"] != "mapped" and "synonyms" not in res["candidates"][0]  # candidates (and payloads) unchanged''')
rep('''    # the same score with a PathBank synonym equal to our name (under the acid / Greek rules) -> mapped
    with patch.object(resolver, "_query", return_value=[_fuzzy_row(8, "2-dehydropantoate", "2-ketopantoate")]):
        res = resolver.map_compound("alpha-ketopantoate")
    assert res["candidates"][0]["synonyms"] == ["2-ketopantoate"]
    assert compound_confirm.confirm_candidate({"name": "alpha-ketopantoate"}, res["candidates"][0]) == "name"''',
    '''    # relaxed fuzzy confirmed by a PathBank synonym of the row -> mapped
    with patch.object(resolver, "_query", return_value=[_fuzzy_row(8, "coenzyme A disulfide", "coenzyme A;CoA")]):
        assert resolver.map_compound("coenzyme A")["status"] == "mapped"''')
rep('''def test_resolver_keeps_synonyms_and_confirms_a_relaxed_fuzzy_match() -> None:''',
    '''def test_resolver_confirms_a_relaxed_fuzzy_match() -> None:''')
P.write_text(s, encoding="utf-8")
print("ok")
