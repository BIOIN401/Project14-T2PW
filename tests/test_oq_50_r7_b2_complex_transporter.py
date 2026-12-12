"""OQ-50 round 7 (review 4): B2 a transporter complex sits where its members are."""
from __future__ import annotations

from test_oq_50_one_model import _payload, _root, _species

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L

NOT_STATED = "location not stated"


def _cx(locs, members=("M1", "M2")):
    return _payload(compounds=["A"], proteins=list(members),
                    extra_entities={"protein_complexes": [{"name": "CX", "components": [{"name": m, "stoichiometry": 1} for m in members]}]},
                    transports=[{"name": "A in", "cargo": "A", "transporters": ["CX"], "from_biological_state": "cytosol", "to_biological_state": "mito"}],
                    element_locations={"compound_locations": [], "protein_locations": [{"protein": n, "biological_state": b} for n, b in locs]})


def _tp(p):
    return D.resolve_model(p).transports[0]["transporters"][0]["place"]


def test_a_transporter_complex_sits_where_its_located_members_are():
    p = _cx([("M1", "mito"), ("M2", "mito")])
    sp = _tp(p)
    assert sp.name == "mitochondrion" and sp.basis == L.INFERRED and "M1" in sp.why and "M2" in sp.why
    assert ("CX", "mitochondrion") in _species(_root(p))


def test_one_located_member_is_enough():
    assert _tp(_cx([("M1", "mito")])).name == "mitochondrion"


def test_members_in_different_places_fall_back_to_the_cargos_from_side():
    sp = _tp(_cx([("M1", "mito"), ("M2", "cytosol")]))
    assert sp.name == "cytosol" and "cargo" in sp.why
