"""Job 191: a step still without a place takes the enzyme's compartment from the Reactome record it cites."""
from t2pw_slim.lookup.reactome import enzyme_key

TWO = {"cytosol", "endoplasmic reticulum membrane"}


def test_enzyme_key():
    er = {"endoplasmic reticulum membrane"}
    assert enzyme_key([(TWO, er)]) == "er_membrane"
    assert enzyme_key([(TWO, {"Golgi membrane"})]) == "golgi_membrane"  # a name of its own, as the molecules' places are
    assert enzyme_key([(TWO, er), (TWO, er)]) == "er_membrane"
    assert enzyme_key([({"cytosol", None}, er)]) is None  # the molecules give one place: theirs, not the enzyme's
    assert enzyme_key([(TWO, TWO)]) is None  # two enzyme places
    assert enzyme_key([(TWO, er | {None})]) is None  # a catalyst that names none
    assert enzyme_key([(TWO, set())]) is None  # no catalyst
