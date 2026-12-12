"""OQ-50 S3: a participant a database added to a step (D-OQ1) has no place of its own and must not veto the shared place of the others."""
from __future__ import annotations

from test_oq_50_one_model import _added, _drawing, _drawn_places, _payload, _root, _sbml_places

from t2pw.vision import locations as L


def test_the_added_participant_does_not_stop_the_other_participants_sharing_a_place():
    el = {"compound_locations": [{"compound": "A", "biological_state": "mito"}, {"compound": "B", "biological_state": "mito"}], "protein_locations": []}
    p = _payload(compounds=["A", "B", _added("coenzyme X")], element_locations=el, reactions=[{"name": "r", "inputs": ["A", "coenzyme X"], "outputs": ["B"]}])
    dm = _drawing(p)
    assert dm["processes"]["reactions"][0]["place_basis"] == L.SHARED
    assert _drawn_places(dm)["r"] == _sbml_places(_root(p))["r"] == "mitochondrion"
