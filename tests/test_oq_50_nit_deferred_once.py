"""OQ-50 nit: resolve_states restarts its search after every merge, so a deferred state was reported once per restart; it is reported once."""
from __future__ import annotations

import copy

from test_oq_50_one_model import _payload

from t2pw.service.final_payload_merge import resolve_states


def test_a_deferred_state_is_listed_once_even_when_another_merge_restarts_the_search():
    p = _payload(
        states=[{"name": "mito hepatocyte", "species": "Homo sapiens", "cell_type": "hepatocyte", "subcellular_location": "mitochondrion"},
                {"name": "mito stellate", "species": "Homo sapiens", "cell_type": "stellate cell", "subcellular_location": "mitochondrion"},
                {"name": "mito", "species": "Homo sapiens", "subcellular_location": "mitochondrion"},
                {"name": "nuc hepatocyte", "species": "Homo sapiens", "cell_type": "hepatocyte", "subcellular_location": "nucleus"},
                {"name": "nuc", "species": "Homo sapiens", "subcellular_location": "nucleus"}],
        extra_entities={"cell_types": [{"name": "hepatocyte"}, {"name": "stellate cell"}]},
        reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "mito"}])
    rep = resolve_states(copy.deepcopy(p), {})
    assert len(rep["merged"]) == 1 and len([d for d in rep["deferred"] if d["state"] == "mito"]) == 1
