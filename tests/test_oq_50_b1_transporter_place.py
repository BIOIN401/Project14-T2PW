"""OQ-50 round 5 B1: a transporter the payload locates itself keeps that place.

enterobactin TonB (inner membrane) was drawn and written on the cargo's from-side (extracellular); TolC (outer membrane) in the cytoplasm;
coenzyme-a CoaX (cytoplasm) in the extracellular space. The cargo's from-side is only the place of a transporter the payload locates nowhere.
"""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload, _root, _species

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L

NOT_STATED = "location not stated"


def _p(rows):
    return _payload(compounds=["A"], proteins=["T"],
                    transports=[{"name": "A in", "cargo": "A", "transporters": ["T"], "from_biological_state": "cytosol", "to_biological_state": "mito"}],
                    element_locations={"compound_locations": [], "protein_locations": [{"protein": "T", "biological_state": b} for b in rows]})


def _tp(p):
    return D.resolve_model(p).transports[0]["transporters"][0]["place"]


def test_a_transporter_with_one_known_place_sits_there_not_on_the_cargo_side():
    p = _p(["mito"])
    sp = _tp(p)
    assert sp.name == "mitochondrion" and sp.basis == L.STATED
    assert ("T", "mitochondrion") in _species(_root(p))


def test_a_transporter_known_in_two_places_is_not_stated():
    p = _p(["mito", "cytosol"])
    sp = _tp(p)
    assert sp.basis == L.NOT_STATED and sp.place is None and "cytosol" in sp.why and "mitochondrion" in sp.why
    assert ("T", NOT_STATED) in _species(_root(p))


def test_a_transporter_known_nowhere_takes_the_cargos_from_side_as_inferred():
    p = _p([])
    sp = _tp(p)
    assert sp.name == "cytosol" and sp.basis == L.INFERRED
    assert ("T", "cytosol") in _species(_root(p))
