"""OQ-76 review 1: S1/S1b a "same as" tag never hides under a box or a caption and never moves to a spot worse than its own; S2 the place caption
beside a transporter is cut to the free room (or left out); S4 it says when the place is inferred."""
from __future__ import annotations

import re

from test_oq_50_one_model import _drawing, _payload

from t2pw.vision import diagram
from t2pw.vision.diagram import render as R

W = 60.0


def _overlap(x, y, rects):
    return sum(max(0.0, min(x + W / 2, r[2]) - max(x - W / 2, r[0])) * max(0.0, min(y + 8, r[3]) - max(y - 8, r[1])) for r in rects)


def test_a_tag_under_a_box_moves_out_from_under_it():
    box = [(70.0, 92.0, 130.0, 108.0)]
    assert _overlap(100.0, 100.0, box) > 0
    x, y = R._clear_tag(100.0, 100.0, W, [], [], None, box)
    assert _overlap(x, y, box) == 0


def test_a_tag_never_moves_to_a_spot_worse_than_its_own():
    # its own spot (y 92..108) clips the box below by 1 px; every spot the search tries (above, below, aside) is inside a wider box
    boxes = [(-500.0, 107.0, 500.0, 200.0), (-500.0, 0.0, 500.0, 92.0)]
    assert 0 < _overlap(100.0, 100.0, boxes) < W * 2
    assert R._clear_tag(100.0, 100.0, W, [], [], None, boxes) == (100.0, 100.0)


def _three(place="Type III cells and a very long second place name"):
    st = [{"name": "ts", "species": "Homo sapiens", "subcellular_location": "cell", "cell_type": place}]
    return _payload(compounds=["A", "B", "C"], proteins=["T", "U", "V"], states=st, locations=("cell",),
                    transports=[{"name": c + " in", "cargo": c, "transporters": [{"entity": t, "biological_state": "ts"}]} for c, t in zip("ABC", "TUV")],
                    element_locations={"compound_locations": [], "protein_locations": []})


def _captions(svg):
    return [(float(x), float(y), t) for x, y, t in re.findall(r'class="chip" x="([\d.]+)" y="([\d.]+)">([^<]*)<', svg)]


def test_a_place_caption_stays_inside_the_canvas_and_clear_of_the_next_box():
    svg = diagram.render_svg(_drawing(_three()), style="bands")
    cw = float(re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+)', svg).group(1))
    boxes = [tuple(map(float, g)) for g in re.findall(r'<g class="n protein[^"]*"[^>]*>(?:<title>[^<]*</title>)?<rect x="([\d.\-]+)" y="([\d.\-]+)" width="([\d.]+)"', svg)]
    caps = _captions(svg)
    assert len(caps) == 3
    for x, y, t in caps:
        assert x + R.tw(t, True) <= cw  # inside the canvas
        for bx, by, bw in boxes:
            if by < y < by + 24 and bx > x:
                assert x + R.tw(t, True) <= bx  # clear of the next box


def _one(inferred):
    st = [{"name": "ts", "species": "Homo sapiens", "subcellular_location": "cell", "cell_type": "Type III cells"},
          {"name": "ts2", "species": "Homo sapiens", "subcellular_location": "apical membrane", "cell_type": "Type III cells"}]
    rows = [{"protein": "T", "biological_state": b} for b in (("ts", "ts2") if inferred else ("ts",))]
    return _payload(compounds=["A"], proteins=["T"], states=st, locations=("cell",), transports=[{"name": "A in", "cargo": "A", "transporters": ["T"]}],
                    element_locations={"compound_locations": [], "protein_locations": rows})


def test_a_caption_says_when_the_place_is_inferred():
    assert [t for _, _, t in _captions(diagram.render_svg(_drawing(_one(True)), style="cell"))] == ["Type III cells (inferred)"]
    assert [t for _, _, t in _captions(diagram.render_svg(_drawing(_one(False)), style="cell"))] == ["Type III cells"]


def test_a_caption_with_no_room_for_three_letters_is_left_out():
    # one transporter in a narrow canvas (332 px): "(inferred)" takes the room, the letters do not fit, so nothing is drawn (the transporter's hover text still has the whole place)
    assert _captions(diagram.render_svg(_drawing(_one(True)), style="bands")) == []
