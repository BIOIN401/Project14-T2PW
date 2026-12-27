"""Job 259: a side label under another box moves to a free spot inside its place; one that meets nothing stays."""
from t2pw_slim.vendor.diagram.render import CELL, Node
from t2pw_slim.vendor.diagram.stubs import clear_stubs


def _label(name, x, y):
    n = Node(("compound", name), "compound", name)
    n.make_side(None)
    n.x, n.y = x, y
    return n


def _meet(a, b):
    r, s = a.rect(), b.rect()
    return r[0] < s[2] and s[0] < r[2] and r[1] < s[3] and s[1] < r[3]


def test_covered_labels_part_and_stay_in_their_place():
    a, b, far = _label("NADPH", 100, 100), _label("diphosphate", 105, 102), _label("water", 300, 300)
    area = (0, 0, 400, 400)
    clear_stubs([a, b, far], [], [area], 800, 800, CELL)
    assert not _meet(a, b) and (far.x, far.y) == (300, 300)
    for n in (a, b):
        r = n.rect()
        assert r[0] >= area[0] and r[1] >= area[1] and r[2] <= area[2] and r[3] <= area[3]


def test_no_free_spot_keeps_the_label():
    a, b = _label("NADPH", 100, 100), _label("diphosphate", 100, 100)
    clear_stubs([a, b], [], [(70, 90, 130, 110)], 800, 800, CELL)
    assert (a.x, a.y, b.x, b.y) == (100, 100, 100, 100)
