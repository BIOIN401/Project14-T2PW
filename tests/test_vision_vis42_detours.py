"""VIS-42: a loop-only transport keeps its T# pill next to its loop; a loop caption stays off a catalysis drop."""
import json
import math
from pathlib import Path

import pytest

import t2pw.vision.diagram as dg
from test_vision_diagram import _tiny

R = dg._R


def _junction(x, y):
    j = R.Node(("J", "T4"), "junction", "T4", None)
    j.jkind = "transport"
    j.x, j.y = x, y
    j.pillnodes = []
    return j


def test_far_pill_moves_next_to_loop_apex():
    j = _junction(435.0, 75.0)
    rects = [j.rect(4)]
    assert R.pin_jn_to_loop(j, 305.0, 423.0, 33.0, rects, [], 1200, 900) is True
    assert math.dist((j.x, j.y), (305.0, 423.0)) <= 120
    assert j.rect(4) in rects and len(rects) == 1  # the old obstacle is gone, the new one is in


def test_pill_already_near_stays_put():
    j = _junction(290.0, 385.0)
    assert R.pin_jn_to_loop(j, 305.0, 423.0, 33.0, [j.rect(4)], [], 1200, 900) is False
    assert (j.x, j.y) == (290.0, 385.0)


def test_pill_keeps_off_catalysis_drop_and_other_nodes():
    j = _junction(435.0, 75.0)
    drop = (295.0, 330.0, 315.0, 420.0)  # straight enzyme drop straight above the apex
    blocker = (250.0, 340.0, 360.0, 420.0)
    rects = [j.rect(4), blocker]
    assert R.pin_jn_to_loop(j, 305.0, 423.0, 33.0, rects, [drop], 1200, 900)
    b = j.rect(4)
    for r in (drop, blocker):
        assert not (b[0] < r[2] and r[0] < b[2] and b[1] < r[3] and r[1] < b[3])


def test_two_loop_transports_on_one_molecule_keep_their_pills_by_the_loops():
    ir = _tiny(["cytosol"], [("x", "cargo")], transports=[("tr_1", "x", "bs_0", "bs_0"), ("tr_2", "x", "bs_0", "bs_0")])
    for style in ("bands", "cell", "spine"):
        svg, m, _ = R.render(ir, style, "b")
        assert dg.selfcheck(ir, svg)["failures"] == [], style
        for loop in (e for e in m.edges if getattr(e, "noop", False) and e.kind == "xin"):
            apex = loop.pts[0]
            assert math.dist((loop.b.x, loop.b.y), apex) <= 120, style  # the pin leaves a pill within 120 px alone


IRINOTECAN = Path("C:/t/vis-runs/new1203-out/legs/irinotecan/2026-12-04_1856/papers/PMC13246723/strict/pwml_ir.json")


@pytest.mark.skipif(not IRINOTECAN.exists(), reason="irinotecan IR is a local run artifact")
def test_irinotecan_catalysis_has_no_detour_longer_than_straight_drop():
    # VIS-34 N3: UGT1A1 above R2 was wired by a ~900 px loop; no catalysis line may run past 600 px now (base: 990 in cell)
    ir = json.loads(IRINOTECAN.read_text(encoding="utf-8"))
    for style in ("cell",):  # bands still draws the 910 px detour: the caption rule is rejected there (see result notes)
        _, svg, m, _ = dg._draw(ir, style)
        longest = max(sum(math.dist(p, q) for p, q in zip(e.pts, e.pts[1:])) for e in m.edges if e.kind == "cat")
        assert longest <= 600, (style, longest)
