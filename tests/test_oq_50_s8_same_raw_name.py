"""OQ-50 S8: two entities of one kind that are NOT one entity (conflicting ids) never show one label: each shows its own row name."""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload, _root, _species


def test_same_raw_name_with_conflicting_ids_shows_the_row_names():
    rows = [{"name": "alpha-D-glucose", "raw_name": "glucose", "chebi_id": "CHEBI:17925"}, {"name": "beta-D-glucose", "raw_name": "glucose", "chebi_id": "CHEBI:15903"}]
    p = _payload(compounds=rows + ["Z"], reactions=[{"name": "r", "inputs": ["alpha-D-glucose", "beta-D-glucose"], "outputs": ["Z"], "biological_state": "cytosol"}])
    want = ["Z", "alpha-D-glucose", "beta-D-glucose"]
    assert sorted(e["name"] for e in _drawing(p)["entities"]["compounds"]) == want
    assert sorted(n for n, _ in _species(_root(p))) == want


def test_one_raw_name_on_one_entity_is_still_the_name_shown():
    p = _payload(compounds=[{"name": "alpha-D-glucose", "raw_name": "glucose"}, "Z"],
                 reactions=[{"name": "r", "inputs": ["glucose"], "outputs": ["Z"], "biological_state": "cytosol"}])
    assert sorted(e["name"] for e in _drawing(p)["entities"]["compounds"]) == ["Z", "glucose"]
