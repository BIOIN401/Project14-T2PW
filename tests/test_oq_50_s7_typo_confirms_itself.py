"""OQ-50 S7: a row's own name is not a confirmation of itself, so the spelling the mapped record confirms wins over a typo (biotin dethibiotin)."""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload, _root, _species


def test_the_confirmed_spelling_wins_over_the_typo_in_both_outputs():
    typo = {"name": "dethibiotin", "chebi_id": "CHEBI:1", "enrichment": {"compound": {"primary_name": "dethiobiotin"}}}
    p = _payload(compounds=[typo, {"name": "dethiobiotin", "chebi_id": "CHEBI:1"}, "Z"],
                 reactions=[{"name": "r", "inputs": ["dethibiotin"], "outputs": ["Z"], "biological_state": "cytosol"}])
    assert sorted(e["name"] for e in _drawing(p)["entities"]["compounds"]) == ["Z", "dethiobiotin"]
    assert ("dethiobiotin", "cytosol") in _species(_root(p))
