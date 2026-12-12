"""OQ-76 (OQ-50 merge review S1): the caption under a step ("place: not stated") must not cover an arrowhead, a catalysis end, an "or" pill or the spine
crossing caption of the same step; S3: a state marked as a default place keeps the mark only while the registry gives it no place
(a stated cell type or tissue is a place, not a default)."""
from __future__ import annotations

from types import SimpleNamespace as NS

from t2pw.vision import diagram
from t2pw.vision.diagram import render as R


def _node(kind, x, y, w, h, **kw):
    n = NS(kind=kind, x=x, y=y, w=w, h=h, merge_note="", note="", **dict({"pbnote": ""}, **kw))
    n.rect = lambda pad=0: (n.x - n.w / 2 - pad, n.y - n.h / 2 - pad, n.x + n.w / 2 + pad, n.y + n.h / 2 + pad)
    return n


def _edge(kind, pts, cpill=None, rev=False):
    return NS(kind=kind, pts=pts, cpill=cpill, rev=rev, a=None, b=None)


def _rect(n):
    cdx, cdy = getattr(n, "capo", (0, 0))
    x0, y0 = n.x - n.w / 2 + cdx, n.y + n.h / 2 + 1 + cdy
    return (x0, y0, x0 + R.tw(n.pbnote, True) + 10, y0 + 14)


def _hits(r, x, y):
    return r[0] <= x <= r[2] and r[1] - 3 <= y <= r[3] + 3


def test_a_caption_moves_off_an_arrowhead_under_its_step():
    j = _node("junction", 200, 100, 30, 20, pbnote="place: not stated")
    e = _edge("prod", [(200, 140), (200, 120)])  # an arrowhead tip lies under the step's box (a side product)
    assert _hits(_rect(j), 200, 120)  # the scene: the default spot covers the tip
    R.place_captions([j], [e], 600)
    assert hasattr(j, "capo") and not _hits(_rect(j), *e.pts[-1])


def test_a_caption_moves_off_an_or_pill():
    j = _node("junction", 200, 100, 30, 20, pbnote="place: not stated")
    e = _edge("cat", [(185, 140), (185, 112)], cpill=("or", "alt"))  # pill_at: 26 px from the molecule end (185, 160)
    px, py = R.pill_at(e)
    assert _hits(_rect(j), px, py)
    R.place_captions([j], [e], 600)
    assert not _hits(_rect(j), px, py)


def test_the_spine_crossing_caption_moves_with_the_stack_and_is_judged_too():
    j = _node("junction", 200, 100, 30, 20, pbnote="place: not stated", cross="synaptic vesicle \u2192 location not stated")
    pill = _edge("cat", [(185, 153), (185, 113)], cpill=("or", "alt"))  # a pill that only the crossing caption (one row under the place caption) reaches
    px, py = R.pill_at(pill)
    cw = R.tw(j.cross, True) / 2
    cap_y = j.y + j.h / 2 + 1 + 15
    assert j.x - cw <= px <= j.x + cw and cap_y - 4 <= py <= cap_y + 14  # the scene: only the crossing caption covers it
    R.place_captions([j], [pill], 800)
    dx, dy = getattr(j, "capo", (0, 0))
    assert (dx, dy) != (0, 0)
    ys = j.y + j.h / 2 + 1 + dy + 15
    assert not (j.x - cw + dx <= px <= j.x + cw + dx and ys - 4 <= py <= ys + 14)
    assert (j.x - cw - 3 + dx, ys - 1, j.x + cw + 3 + dx, ys + 11) in R.caption_boxes([j])  # the routing obstacle follows it


def test_a_caption_keeps_off_a_line_that_is_not_its_steps_but_not_off_its_own():
    own = _node("junction", 200, 100, 30, 20, pbnote="place: not stated")
    foreign = _edge("sub", [(100, 117), (320, 117)])  # a long horizontal line through the usual spot, belonging to another step
    R.place_captions([own], [foreign], 600)
    r = _rect(own)
    assert hasattr(own, "capo") and not (r[1] - 4 < 117 < r[3] + 4)
    mine = _edge("sub", [(100, 117), (320, 117)])
    mine.a = own
    own2 = _node("junction", 200, 100, 30, 20, pbnote="place: not stated")
    mine.a = own2
    R.place_captions([own2], [mine], 600)
    assert not hasattr(own2, "capo")  # its own lines never push the caption


def test_a_caption_with_nothing_under_it_does_not_move():
    j = _node("junction", 200, 100, 30, 20, pbnote="place: not stated")
    R.place_captions([j], [_edge("prod", [(400, 100), (380, 100)])], 600)
    assert not hasattr(j, "capo")


def _payload(cell_type):
    st = [{"name": "cyto", "subcellular_location": "cytoplasm", "species": "Homo sapiens"},
          dict({"name": "AutoState_Homo_cell", "subcellular_location": "cell", "species": "Homo sapiens", "subcellular_location_is_default": True},
               **({"cell_type": cell_type} if cell_type else {}))]
    return {"entities": {"compounds": [{"name": n} for n in ("alpha", "beta", "gamma", "delta")], "proteins": [{"name": "EnzA"}, {"name": "EnzB"}],
                         "subcellular_locations": [{"name": "cytoplasm"}]},
            "biological_states": st,
            "processes": {"reactions": [{"name": "r1", "inputs": ["alpha"], "outputs": ["beta"], "enzymes": ["EnzA"], "biological_state": "cyto"},
                                        {"name": "r2", "inputs": ["gamma"], "outputs": ["delta"], "enzymes": ["EnzB"], "biological_state": "AutoState_Homo_cell"}],
                          "transports": [], "interactions": []}}


def test_a_default_mark_is_not_carried_by_a_state_with_a_stated_cell_type():
    from t2pw.vision.drawing_model import from_payload
    marks = lambda ct: [s.get("place_is_default") for s in from_payload(_payload(ct), "x")[0]["biological_states"] if s["name"] == "AutoState_Homo_cell"]  # noqa: E731
    assert marks("") == [True]  # a default whole-cell place keeps its mark
    assert marks("hepatocyte") == [None]
    dm = from_payload(_payload("hepatocyte"), "x")[0]
    svg = diagram.render_svg(dm, style="cell")
    assert "place not stated in the paper (default)" not in svg and diagram.selfcheck(dm, svg)["failures"] == []
