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


def _pair(chord, tpl=195):
    """Hand-built interaction with edges 1 (Left, hidden) and 2 (Right) whose visible curve runs `chord` units."""
    edges = [{"id": 1, "hidden": True, "visualization-template-id": tpl, "path": f"M{chord} 0 C0 0 0 0 0 0"},
             {"id": 2, "hidden": False, "visualization-template-id": tpl, "path": f"M0 0 C0 0 0 0 {chord} 0"}]
    ivs = [{"id": 9, "interaction_compound_visualizations": [{"edge-id": 1, "side": "Left"}, {"edge-id": 2, "side": "Right"}]}]
    return {"edges": edges, "interaction-visualizations": ivs}


def test_a_near_binding_pair_stays_drawn_and_a_far_one_is_hidden():
    near, far = _pair(lay.LONG_BINDING - 1), _pair(lay.LONG_BINDING + 1)
    lay._hide_long_binding(near)
    lay._hide_long_binding(far)
    assert not _by_id(near)[2]["hidden"]
    assert _by_id(far)[1]["hidden"] and _by_id(far)[2]["hidden"]


def test_a_long_binding_interaction_in_a_laid_out_picture_has_both_edges_hidden_and_the_records_stay(monkeypatch):
    items = _interacting_chain(8, 0, 6, public=True)
    e = _by_id(items)
    assert _chord(e[901]) > lay.LONG_BINDING and e[900]["hidden"] and e[901]["hidden"]
    assert items["interaction-visualizations"] and len(items["edges"]) == len(_interacting_chain(8, 0, 6)["edges"])
    monkeypatch.setattr(lay, "LONG_BINDING", 10000)  # nothing is long: the same pair stays drawn
    assert not _by_id(_interacting_chain(8, 0, 6, public=True))[901]["hidden"]


def test_the_chooser_off_path_hides_too(monkeypatch):
    monkeypatch.setenv("T2PW_LAYOUT_CHOOSER", "0")
    e = _by_id(_interacting_chain(8, 0, 6, public=True))
    assert e[900]["hidden"] and e[901]["hidden"]


def test_activation_and_inhibition_edges_are_never_hidden():
    items = _interacting_chain(8, 0, 6)  # VIS-11: _relayout hides by itself now; undo that, then retag the pair as Activation
    for e in items["edges"]:
        if e["id"] in (900, 901):
            e["visualization-template-id"] = 149
            e["hidden"] = e["id"] == 900
    lay._hide_long_binding(items)
    assert not _by_id(items)[901]["hidden"]
