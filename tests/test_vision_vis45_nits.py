"""VIS-45 review nits: a line routed by the last-resort retry is known to the main grid; a region named "cell" keeps its
heading when no cell outline is drawn."""
import t2pw.vision.diagram as dg
from t2pw.vision.diagram import render as R


def _node(nid, x, y):
    n = R.Node(nid, "compound", nid)
    n.x, n.y, n.w, n.h = x, y, 30, 30
    return n


def _hsegs(pts):
    return [(p[1], min(p[0], q[0]), max(p[0], q[0])) for p, q in zip(pts, pts[1:]) if abs(p[1] - q[1]) < .5 and abs(p[0] - q[0]) > .5]


def test_line_laid_after_a_retried_line_keeps_off_it():
    a, b, c, d = _node("a", 55, 205), _node("b", 355, 205), _node("c", 105, 205), _node("d", 305, 205)
    walls = [(20, 170, 29, 240), (80, 170, 89, 240), (20, 170, 89, 179), (20, 230, 89, 239)]  # a is boxed in: the main route fails
    e1, e2 = R.Edge(a, b, "prod"), R.Edge(c, d, "prod")
    e1.nodes_all = [a, b]
    assert R.route_edges([e1, e2], 400, 400, walls, None) == 0
    assert e1.pts[0][1] == 205 and e1.pts[-1][1] == 205  # e1 was retried among the bare node boxes: straight along y=205
    for y1, x0, x1 in _hsegs(e1.pts):
        for y2, u0, u1 in _hsegs(e2.pts):
            assert not (abs(y1 - y2) < 1 and min(x1, u1) - max(x0, u0) > 8), "e2 lies on the retried line"


def _cell_ir():
    return {
        "pathway": {"key": "pathway_1", "name": "Synthetic", "subject": "Metabolic"},
        "species": [{"key": "sp_1", "name": "Testus"}],
        "subcellular_locations": [{"key": "scl_1", "name": "cell"}],
        "cell_types": [],
        "biological_states": [{"key": "bs_1", "name": "cell state", "species_key": "sp_1", "subcellular_location_key": "scl_1"}],
        "entities": {"compounds": [{"key": f"c_{n}", "name": f"compound {n}", "class": "compound"} for n in "AB"],
                     "proteins": [], "nucleic_acids": [], "protein_complexes": []},
        "processes": {"reactions": [
            {"key": "rxn_1", "name": "step 1", "direction": ">", "biological_state_key": "bs_1",
             "left": [{"key": "l", "entity_type": "compound", "entity_key": "c_A", "stoichiometry": 1}],
             "right": [{"key": "r", "entity_type": "compound", "entity_key": "c_B", "stoichiometry": 1}],
             "enzymes": [], "spontaneous": False}], "transports": [], "interactions": []},
    }


def test_region_named_cell_keeps_its_heading_without_cell_outlines(monkeypatch):
    real = R.layout_cell

    def no_outlines(m):
        lay = real(m)
        m.cell_boxes = []
        return lay

    monkeypatch.setattr(R, "layout_cell", no_outlines)
    svg = R.render(_cell_ir(), "cell", "b")[0]
    assert '<text class="rlabel cell"' in svg
    monkeypatch.setattr(R, "layout_cell", real)
    assert '<text class="rlabel cell"' not in R.render(_cell_ir(), "cell", "b")[0]  # with its outline the heading is still not repeated
