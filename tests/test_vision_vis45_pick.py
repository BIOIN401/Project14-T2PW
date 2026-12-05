"""VIS-45: the drawing score counts lines that run side by side (near parallel), so a drawing with doubled lines loses to one
without when the rest is close."""
from types import SimpleNamespace as NS

from t2pw.vision.checks import layout_metrics as LM


def _pair(y1, y2, x1=20, x2=180, same_start=False):
    """Two horizontal lines x1..x2 at y1 and y2, each ending on its own small node (same_start: one node for both starts)."""
    box = lambda x, y: (x - 6, y - 1, x, y + 1) if x == x1 else (x, y - 1, x + 6, y + 1)  # noqa: E731
    e1, e2 = NS(pts=[(x1, y1), (x2, y1)]), NS(pts=[(x1, y2), (x2, y2)])
    nodes = [box(x1, y1), box(x2, y1), box(x1, y2), box(x2, y2)]
    if same_start:
        nodes = [box(x1, y1), box(x2, y1), (x1 - 6, min(y1, y2) - 1, x1, max(y1, y2) + 1), box(x2, y2)]
    return [e1, e2], [(set(), {}, b, None) for b in nodes]


def test_lines_side_by_side_are_counted():
    assert LM._near_parallel(*_pair(10, 18)) == 1


def test_far_apart_short_or_joined_lines_are_not_counted():
    assert LM._near_parallel(*_pair(10, 40)) == 0
    assert LM._near_parallel(*_pair(10, 18, x1=20, x2=40)) == 0  # only 20 px side by side
    assert LM._near_parallel(*_pair(10, 18, same_start=True)) == 0  # two lines out of one node


def test_score_prefers_the_drawing_without_doubled_lines():
    same = dict(crossings=4, long_edges=3, edge_length=5000)
    assert LM.layout_score(dict(same, near_parallel=2)) - LM.layout_score(same) == 2 * LM.SCORE_W["near_parallel"]
