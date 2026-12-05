"""VIS-40: a region caption never borrows a cell type from a placement-only state; no doubled "cell" heading."""
import re

import t2pw.vision.diagram as dg
from test_vision_diagram import _tiny

R = dg._R


def _texts(svg):
    return re.findall(r">([^<>]+)<", svg)


def _placement_only_cell_type():
    ir = _tiny(["cell"], [("a", "alpha"), ("b", "beta")], reactions=[("rxn_1", "bs_0", ["a"], ["b"])])
    ir["cell_types"] = [{"key": "ct_1", "name": "cell line"}]
    # same location, has a cell type, but no reaction / molecule is placed in it
    ir["biological_states"].append({"key": "bs_1", "name": "placement", "subcellular_location_key": "scl_0", "cell_type_key": "ct_1"})
    return ir


def test_caption_ignores_a_placement_only_state_cell_type():
    ir = _placement_only_cell_type()
    for style in ("bands", "cell"):
        svg = R.render(ir, style, "b")[0]
        assert "cell line" not in _texts(svg) and dg.selfcheck(ir, svg)["failures"] == []


def test_caption_keeps_the_cell_type_of_a_drawn_state():
    ir = _placement_only_cell_type()
    ir["biological_states"][0]["cell_type_key"] = "ct_1"
    for style in ("bands", "cell"):
        assert any("cell line" in t for t in _texts(R.render(ir, style, "b")[0])), style


def test_cell_outline_and_inner_region_do_not_both_say_cell():
    ir = _tiny(["cell"], [("a", "alpha"), ("b", "beta")], reactions=[("rxn_1", "bs_0", ["a"], ["b"])])
    svg = R.render(ir, "cell", "b")[0]
    assert _texts(svg).count("cell") == 1 and dg.selfcheck(ir, svg)["failures"] == []
