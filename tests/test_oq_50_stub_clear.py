"""OQ-50: a side stub that snapping pushed into the next row's node slides one cell, and a stub that is clear stays."""
from t2pw.vision.diagram.render import CELL, clear_stub_slots


class N:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h, self.slots = x, y, w, h, None

    def rect(self, pad=0):
        return (self.x - self.w / 2 - pad, self.y - self.h / 2 - pad, self.x + self.w / 2 + pad, self.y + self.h / 2 + pad)


def _case(stub_y, node_y):
    step = N(1325, 485, 30, 20)
    stub = N(1325, stub_y, 36, 22)
    step.slots = {1: [stub]}
    other = N(1265, node_y, 150, 42)  # the neighbour row's node, wider than the stub's column
    return step, stub, other


def _meet(a, b):
    r, q = a.rect(), b.rect()
    return r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3]


def test_stub_meeting_the_next_rows_node_moves_toward_its_step():
    step, stub, other = _case(525, 555)  # enterobactin: stub bottom 536, node top 534
    assert _meet(stub, other)
    clear_stub_slots([step, stub, other])
    assert stub.y == 525 - CELL and not _meet(stub, other) and not _meet(stub, step)


def test_stub_goes_away_when_toward_would_meet_more():
    step = N(700, 1360, 30, 20)  # chlorophyll: the product node is level with the step, the stub hangs below
    stub = N(775, 1396, 130, 22)
    step.slots = {1: [stub]}
    other = N(905, 1365, 150, 42)  # bottom 1386, stub top 1385
    assert _meet(stub, other)
    clear_stub_slots([step, stub, other])
    assert stub.y == 1396 + CELL and not _meet(stub, other)


def test_clear_stub_does_not_move():
    step, stub, other = _case(525, 600)
    clear_stub_slots([step, stub, other])
    assert stub.y == 525
