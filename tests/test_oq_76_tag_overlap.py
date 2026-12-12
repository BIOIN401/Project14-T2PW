"""OQ-76 (a): a "same as" tag that overlaps another tag, or is crossed by another edge's line, moves clear of both (ent-item6 "same as I4"
sat on I2's line and under the I2 tag)."""
from __future__ import annotations

from t2pw.vision.diagram import render as R

# ent-item6 auto: I2's line is y=105 (tag centred (840, 92)); I4's line is y=115 (tag centred (820, 102), on I2's line)
I2 = (840.0 - 29.4, 84.0, 840.0 + 29.4, 100.0)
L2, L4 = [(790.0, 105.0), (1000.0, 105.0)], [(790.0, 115.0), (1000.0, 115.0)]


def _clear(x, y, w, rects, lines):
    return not any(r[0] < x + w / 2 and x - w / 2 < r[2] and r[1] < y + 8 and y - 8 < r[3] for r in rects) and \
        not any(min(a[1], b[1]) < y + 8 and y - 8 < max(a[1], b[1]) and min(a[0], b[0]) < x + w / 2 and x - w / 2 < max(a[0], b[0])
                for p in lines for a, b in zip(p[:-1], p[1:]))


def test_the_tag_moves_clear_of_the_other_tag_and_of_both_lines():
    assert not _clear(820.0, 102.0, 58.8, [I2], [L2, L4])  # the scene is a real overlap
    x, y = R._clear_tag(820.0, 102.0, 58.8, [I2], [L2, L4], L4)
    assert _clear(x, y, 58.8, [I2], [L2, L4])


def test_a_tag_crossed_by_another_line_alone_moves_too():
    x, y = R._clear_tag(820.0, 102.0, 58.8, [], [L2, L4], L4)
    assert (x, y) != (820.0, 102.0) and _clear(x, y, 58.8, [], [L2, L4])


def test_a_tag_on_its_own_line_only_does_not_move():
    assert R._clear_tag(820.0, 102.0, 58.8, [], [L4, [(0.0, 300.0), (50.0, 300.0)]], L4) == (820.0, 102.0)
