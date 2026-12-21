from t2pw_slim.lookup.kegg_target import best_map, exact_ids, metabolic, metabolic_maps, query


def test_query_has_no_comma():
    assert query("2,3-bisphosphoglycerate") == "2+3-bisphosphoglycerate"


def test_exact_ids_needs_one_exact_name():
    txt = "cpd:C00079\tL-Phenylalanine; Phenylalanine\ncpd:C02057\tPhenylalanine ester\n"
    assert exact_ids(txt, "phenylalanine") == ["C00079"]
    assert exact_ids(txt, "phenyl") == []


def test_metabolic_maps_drop_overviews_and_signalling():
    txt = "cpd:C1\tpath:map00310\ncpd:C1\tpath:map01100\ncpd:C1\tpath:map02010\ncpd:C1\tpath:map00999\n"
    assert metabolic_maps(txt) == ["00310"]
    assert metabolic(996) and not metabolic(997) and metabolic(1059) and not metabolic(1060)


def test_best_map_most_then_lowest():
    assert best_map({"00230": 3, "00240": 5, "00010": 5}) == "00010"
    assert best_map({}) is None


def test_hydrolysis_is_water_plus_ec3():
    from t2pw_slim.lookup.kegg_target import hydrolysis
    assert hydrolysis(["C00492", "C00001"], ["3.2.1.22"])
    assert not hydrolysis(["C00492", "C00001"], ["4.4.1.13"])  # a lyase with water: the target is still a main product
    assert not hydrolysis(["C00089"], ["3.2.1.22"])
