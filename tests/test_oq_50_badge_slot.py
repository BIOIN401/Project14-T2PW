"""OQ-50 round 5: a step's side molecules never sit over its "x2 in data" badge (urea R3 21 % under the H+ pill, R6 24 % under the H2O pill)."""
from __future__ import annotations

from types import SimpleNamespace as NS

from t2pw.vision.diagram import render as R


class _Box(NS):
    def rect(self, pad=0):
        return (self.x - self.w / 2 - pad, self.y - self.h / 2 - pad, self.x + self.w / 2 + pad, self.y + self.h / 2 + pad)


def _scene(note):
    stub = _Box(kind="compound", x=100, y=115, w=40, h=20, slots=None)
    j = _Box(kind="junction", x=100, y=100, w=10, h=10, merge_note=note, note="", cross="", slots={1: [stub]})
    return j, stub


def test_a_slot_over_the_badge_slides_clear_of_it():
    j, stub = _scene("\u00d72 in data")
    box = R.caption_boxes([j])[0]
    assert box[1] < stub.rect()[3] and stub.rect()[1] < box[3]  # the scene is a real overlap
    R.clear_stub_slots([j, stub])
    box, a = R.caption_boxes([j])[0], stub.rect()
    assert not (a[0] < box[2] and box[0] < a[2] and a[1] < box[3] and box[1] < a[3])


def test_a_slot_with_no_badge_does_not_move():
    j, stub = _scene("")
    R.clear_stub_slots([j, stub])
    assert stub.y == 115



def test_a_spine_transport_caption_has_a_canvas_halo_where_the_steps_own_line_runs_through_it():
    css = R._css() if hasattr(R, "_css") else open(R.__file__.replace("render.py", "diagram.css"), encoding="utf-8").read()
    rule = next(x for x in css.split("}") if "jn text.xcap" in x)
    assert "paint-order:stroke" in rule and "stroke:var(--canvas)" in rule  # irinotecan_live T3: its line ran through its own "liver -> gut lumen" label
