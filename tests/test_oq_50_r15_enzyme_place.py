"""OQ-50 Ruling 15: a step with no stated place may take the place of its enzyme, always "inferred", only for the allowed steps."""
from __future__ import annotations

from test_oq_50_one_model import NOT_STATED, _drawing, _drawn_places, _payload, _root, _sbml_places

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L


def _p():
    el = {"compound_locations": [], "protein_locations": [{"protein": "CYP3A4", "biological_state": "mito"}]}
    en = [{"entity": "CYP3A4"}]
    return _payload(proteins=["CYP3A4"], element_locations=el, reactions=[
        {"name": "oxidation", "inputs": ["A"], "outputs": ["B"], "enzymes": en},
        {"name": "other step", "inputs": ["A"], "outputs": ["B"], "enzymes": en}])


def test_off_by_default_every_step_stays_not_stated():
    r = D.resolve_model(_p())
    assert [x.basis for x in r.reactions] == [L.NOT_STATED, L.NOT_STATED]


def test_an_allowed_step_takes_its_enzymes_place_as_inferred_in_both_outputs(monkeypatch):
    monkeypatch.setattr(D, "ENZYME_PLACE_STEPS", frozenset({D._norm("oxidation")}))
    p = _p()
    r = D.resolve_model(p)
    assert r.reactions[0].basis == L.INFERRED and r.reactions[0].name == "mitochondrion"
    assert r.reactions[1].basis == L.NOT_STATED  # a step the review did not allow
    dm = _drawing(p)
    assert dm["processes"]["reactions"][0]["place_basis"] == L.INFERRED
    assert _drawn_places(dm)["oxidation"] == _sbml_places(_root(p))["oxidation"] == "mitochondrion"
    assert _drawn_places(dm)["other step"] == _sbml_places(_root(p))["other step"] == NOT_STATED
