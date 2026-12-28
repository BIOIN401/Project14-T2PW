"""A105: a Reactome entry is not joined to another molecule's compound through its list of names."""
from t2pw_slim.lookup.http import FetchError
from t2pw_slim.lookup.reactome import molecule_names, own_names, two_molecules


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


def _rec(i, r=False, base=None):
    return {"id": i, "is_r_group": r, "relations": [{"type": "is conjugate base of", "id": base}] if base else []}


def test_two_molecules_are_two_structures():
    recs = {"1": _rec("1"), "2": _rec("2"), "a": _rec("a", base="1"), "b": _rec("b", base="1"), "R": _rec("R", r=True)}
    assert two_molecules("1", "2", recs.get)
    assert not two_molecules("1", "a", recs.get) and not two_molecules("a", "b", recs.get)
    assert not two_molecules("1", "R", recs.get) and not two_molecules("1", "unknown", recs.get)


def test_a_record_that_cannot_be_read_keeps_two_apart():
    def down(chebi):
        raise FetchError("down")
    assert two_molecules("1", "2", down) and not two_molecules("1", "2", lambda chebi: None)


def test_a_name_two_molecules_list_is_neithers():
    acid = _e("linoleate", "1", "LINA", "linoleate", "18:2(n-6)")
    coa = _e("LA-CoA", "2", "LA-CoA", "18:2(n-6)")
    one = _e("TPA-CoA", "3", "TPA-CoA", "(6Z)-TPA-CoA")
    two = _e("TPA-CoA", "4", "TPA-CoA", "(9Z)-TPA-CoA")
    own_names([acid, coa, one, two], [], _rec)
    assert acid["syns"] == ["LINA", "linoleate", "linoleate"] and coa["syns"] == ["LA-CoA", "LA-CoA"]
    assert (one["name"], two["name"]) == ("(6Z)-TPA-CoA", "(9Z)-TPA-CoA")


def test_the_entry_whose_full_name_it_is_keeps_it():
    owner, other = _e("4,4-diMe", "1", "4,4-diMe", "long one"), _e("other sterol", "2", "other sterol", "4,4-diMe")
    own_names([owner, other], [], _rec)
    assert owner["name"] == "4,4-diMe" and other["syns"] == ["other sterol", "other sterol"]


def test_a_databases_internal_entry_is_no_name():
    ph = "phys-ent-participant85083"
    assert molecule_names(["O2", ph, "dioxygen"]) == ("dioxygen", ["O2", "dioxygen", "dioxygen"])
    assert molecule_names(["O2", ph]) == ("O2", ["O2", "O2"])
    assert molecule_names([ph]) == (ph, [ph])  # nothing better: what stood is kept
    assert molecule_names(["ATP", "ATP(4-)"]) == ("ATP(4-)", ["ATP", "ATP(4-)"]) and molecule_names([]) == ("?", [])
