"""OQ-50 B5: which spellings are one place is decided once, in resolve_model, and both outputs read it.

The SBML used to merge spellings of a place (cytosol / cytoplasm; leaflet spellings) in its own compartment code while the drawing kept
two places; the check needed an alias table to cope (lipid-a: 7 errors without it). Now the resolved model gives one place, the drawing
model has one place for both states, and the SBML compartment lists the other spelling.
"""
from __future__ import annotations

from test_oq_50_one_model import _compartments, _drawing, _payload, _root, _species

from t2pw.vision import drawing_model as D


def _p(a="cytosol", b="cytoplasm", transport=False):
    return _payload(locations=(a, b), compounds=("A", "B", "C"),
                    states=[{"name": "s1", "species": "Homo sapiens", "subcellular_location": a},
                            {"name": "s2", "species": "Homo sapiens", "subcellular_location": b}],
                    reactions=[{"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "s1"},
                               {"name": "r2", "inputs": ["B"], "outputs": ["C"], "biological_state": "s2"}],
                    transports=[{"name": "t", "cargo": "A", "from_biological_state": "s1", "to_biological_state": "s2"}] if transport else [])


def test_two_spellings_of_one_place_are_one_place_in_the_resolved_model():
    res = D.resolve_model(_p())
    assert res.reactions[0].key == res.reactions[1].key and res.reactions[0].name == res.reactions[1].name
    assert list(res.place_also.values()) == [["cytoplasm"]]


def test_the_drawing_model_and_the_sbml_agree_without_an_alias_table():
    p = _p()
    dm = _drawing(p)
    states = {s["name"]: s for s in dm["biological_states"]}
    assert states["s1"]["place"] == states["s2"]["place"] == "cytosol"
    assert states["s1"]["subcellular_location_key"] == states["s2"]["subcellular_location_key"]
    assert _compartments(_root(p)) == ["cytosol"]
    assert {c for _, c in _species(_root(p))} == {"cytosol"}


def test_the_two_sides_of_a_transport_are_never_one_place():
    p = _p(transport=True)
    assert D.resolve_model(p).reactions[0].key != D.resolve_model(p).reactions[1].key
    assert _compartments(_root(p)) == ["cytoplasm", "cytosol"]
