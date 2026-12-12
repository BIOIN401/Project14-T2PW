"""OQ-50 Ruling 21: every drawn state carries place_basis, so a counter or check reads the basis and not the name."""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload

from t2pw.vision import locations as L


def test_state_entries_carry_place_basis():
    el = {"compound_locations": [{"compound": "A", "biological_state": "mito"}, {"compound": "B", "biological_state": "mito"}], "protein_locations": []}
    p = _payload(compounds=["A", "B", "C"], element_locations=el,
                 reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"]}, {"name": "q", "inputs": ["C"], "outputs": ["C"]}])
    dm = _drawing(p)
    bases = {s["name"]: s.get("place_basis") for s in dm["biological_states"]}
    assert all("place_basis" in s for s in dm["biological_states"])
    assert L.NOT_STATED in bases.values() or all(v in L.BASES for v in bases.values())
    for s in dm["biological_states"]:
        assert (s["place_basis"] == L.NOT_STATED) == (not s["place"])
