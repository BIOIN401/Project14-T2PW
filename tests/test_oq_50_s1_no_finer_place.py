"""OQ-50 S1: a state that only says "liver" never becomes the finer place of another state that happens to name the liver as its tissue.

"liver state" (no stated fields) matched the TISSUE of a hepatocyte state and took its whole place (cytosol of hepatocyte): a guess at a
finer place. The name must name the whole place of the other state. A state that is only tissue "liver" still merges.
"""
from __future__ import annotations

import copy

from test_oq_50_one_model import _payload

from t2pw.service.final_payload_merge import resolve_states
from t2pw.vision import drawing_model as D

FINER = {"name": "hepatocyte cytosol", "species": "Homo sapiens", "tissue": "liver", "cell_type": "hepatocyte", "subcellular_location": "cytosol"}
BARE = {"name": "liver state", "species": "Homo sapiens"}
R = {"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "liver state"}


def test_the_stage_does_not_merge_into_a_finer_place():
    p = _payload(states=[FINER, BARE], reactions=[R], extra_entities={"cell_types": [{"name": "hepatocyte"}], "tissues": [{"name": "liver"}]})
    out = copy.deepcopy(p)
    rep = resolve_states(out, {})
    assert [s["name"] for s in out["biological_states"]] == ["hepatocyte cytosol", "liver state"] and not rep["merged"]


def test_the_read_side_does_not_copy_a_finer_place_either():
    p = _payload(states=[FINER, BARE], reactions=[R], extra_entities={"cell_types": [{"name": "hepatocyte"}], "tissues": [{"name": "liver"}]})
    name = D.resolve_model(p).reactions[0].name
    assert "hepatocyte" not in name


def test_a_tissue_only_state_still_merges():
    p = _payload(states=[{"name": "Liver", "species": "Homo sapiens", "tissue": "liver"}, BARE], reactions=[R],
                 extra_entities={"tissues": [{"name": "liver"}]})
    out = copy.deepcopy(p)
    assert resolve_states(out, {})["merged"] and [s["name"] for s in out["biological_states"]] == ["Liver"]
