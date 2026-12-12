"""OQ-50 round 5 S3 and N3: the drawn state record says INFERRED for a state the gap resolver made, and the gap default is read by its support.

Round 4 marked the step INFERRED but the state record the drawing keeps still said STATED (irinotecan_live 2, ent-item6 2, enterobactin 2).
"""
from __future__ import annotations

from test_oq_50_n2_gap_default import DEFAULT, SYNTH, _p

from test_oq_50_one_model import _drawing

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L


def _basis(dm, name):
    return next(s["place_basis"] for s in dm["biological_states"] if s["name"] == name)


def test_a_gap_made_state_record_is_inferred():
    dm = _drawing(_p(state_lineage=SYNTH, step_state="mito"))
    assert _basis(dm, "mito") == L.INFERRED
    assert _basis(_drawing(_p(step_state="mito")), "mito") == L.STATED  # control: the same state without the gap resolver's lineage
    assert _basis(dm, "cytosol") == L.STATED
