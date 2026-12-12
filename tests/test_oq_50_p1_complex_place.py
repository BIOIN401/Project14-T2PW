"""OQ-50 P1: a one-component complex is known where its one protein is known (irinotecan steps 0, 1, 7 keep "liver").

The paper locates the protein CES2 (element_locations); the step names the complex "Cocaine esterase" whose one component is CES2.
Identity never crosses kinds, so before the fix the complex had no known place, the step fell to "location not stated", and the drawing
and the SBML both put an enzyme-catalysed liver step in a second box.
"""
from __future__ import annotations

from test_oq_50_one_model import NOT_STATED, _drawing, _drawn_places, _payload, _root, _sbml_places

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L


def _complex_payload(components):
    el = {"compound_locations": [{"compound": "A", "biological_state": "mito"}, {"compound": "B", "biological_state": "mito"}],
          "protein_locations": [{"protein": "CES2", "biological_state": "mito"}]}
    return _payload(proteins=["CES2"], element_locations=el,
                    extra_entities={"protein_complexes": [{"name": "Cocaine esterase", "components": components}]},
                    reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "Cocaine esterase"}]}])


def test_a_step_whose_complex_has_one_located_protein_is_placed_there_in_both_outputs():
    p = _complex_payload([{"name": "CES2", "stoichiometry": 1}])
    assert D.resolve_model(p).reactions[0].name == "mitochondrion"
    dm = _drawing(p)
    assert dm["processes"]["reactions"][0]["place_basis"] == L.SHARED
    assert _drawn_places(dm)["r"] == _sbml_places(_root(p))["r"] == "mitochondrion" != NOT_STATED


def test_a_complex_with_two_components_does_not_borrow_a_places_from_one_of_them():
    p = _complex_payload([{"name": "CES2", "stoichiometry": 1}, {"name": "CES3", "stoichiometry": 1}])
    assert D.resolve_model(p).reactions[0].basis == L.NOT_STATED
