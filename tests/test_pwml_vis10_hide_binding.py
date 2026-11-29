"""VIS-10: a long Binding/Unspecified interaction line is hidden in the picture (src/t2pw/pwml/layout.py)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import t2pw.pwml.layout as lay  # noqa: E402
from t2pw.pwml.layout import _path_points, relayout  # noqa: E402
from test_pwml_vis8_edges import _by_id, _interacting_chain  # noqa: E402


def _chord(edge):
    pts = _path_points(edge["path"])
    return math.dist(pts[0], pts[-1])


def test_a_long_binding_interaction_has_both_edges_hidden_and_a_short_one_stays(monkeypatch):
    far = _by_id(_interacting_chain(8, 0, 6, public=True))
    near = _by_id(_interacting_chain(8, 0, 1, public=True))
    assert _chord(far[901]) > lay.LONG_BINDING and far[900]["hidden"] and far[901]["hidden"]
    monkeypatch.setattr(lay, "LONG_BINDING", 10000)  # nothing is long: the same pair stays drawn
    assert not _by_id(_interacting_chain(8, 0, 6, public=True))[901]["hidden"]
    assert _chord(near[901]) < _chord(far[901])


def test_activation_and_inhibition_edges_are_never_hidden():
    items = _interacting_chain(8, 0, 6)  # laid out, not yet hidden
    for e in items["edges"]:
        if e["id"] in (900, 901):
            e["visualization-template-id"] = 149
    lay._hide_long_binding(items)
    assert not _by_id(items)[901]["hidden"]
