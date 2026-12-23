"""A105: a Reactome entry is not joined to another molecule's compound through its list of names."""
from t2pw_slim.lookup.reactome import own_names


def _e(name, chebi, *syns):
    return {"id": name, "chebi": chebi, "name": name, "syns": list(syns)}


def test_the_full_name_of_another_entry_is_not_borrowed():
    one = _e("dihydroceramide", "CHEBI:1", "DHCE", "dihydroceramide", "N-acylsphingoid")
    any_ = _e("N-acylsphingoid", "CHEBI:2", "CERA", "N-acylsphingoid", "ceramide")
    own_names([one, any_], [("ceramide", [])])
    assert one["syns"] == ["DHCE", "dihydroceramide", "dihydroceramide"] and any_["syns"] == ["CERA", "N-acylsphingoid", "ceramide"]


def test_a_listed_name_two_entries_share_still_joins():
    a, b = _e("LacCer", "CHEBI:1", "LacCer", "Lactosylceramide"), _e("LacCer-d18", "CHEBI:2", "LacCer-d18", "Lactosylceramide")
    own_names([a, b], [("Lactosylceramide", [])])
    assert a["syns"][1] == b["syns"][1] == "Lactosylceramide"


def test_a_compound_another_entry_names_is_not_reached_through_a_list():
    base = _e("sphingoid base", "CHEBI:1", "sphingoid base", "sphingoid")
    named = _e("SPG(1+)", "CHEBI:2", "SPG", "sphingosine")
    own_names([base, named], [("sphingosine", ["Sphingoid"])])
    assert base["syns"] == ["sphingoid base", "sphingoid base"] and named["syns"] == ["SPG", "sphingosine"]


def test_one_entry_keeps_its_charge_form_and_other_names():
    atp = _e("ATP(4-)", "CHEBI:1", "ATP", "ATP(4-)")
    again = _e("ATP(4-)", "CHEBI:1", "ATP", "ATP(4-)")
    own_names([atp, again], [("ATP", ["adenosine triphosphate"])])
    assert atp["syns"] == ["ATP", "ATP(4-)"]


def test_a_wrong_synonym_on_a_compound_does_not_take_another_compounds_name():
    dhce = _e("dihydroceramide", "CHEBI:1", "DHCE", "dihydroceramide")
    cera = _e("N-acylsphingoid", "CHEBI:2", "CERA", "ceramide")
    own_names([dhce, cera], [("dihydroceramide", ["ceramide"]), ("ceramide", [])])
    assert cera["syns"] == ["CERA", "ceramide"]
