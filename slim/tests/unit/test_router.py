"""The grid router of the drawing on literal inputs."""
from t2pw_slim.vendor.diagram.render import CELL, Node, Router


def _node(nid, x, y):
    n = Node(nid, "compound", nid)
    n.x, n.y, n.w, n.h = x, y, 10, 10
    return n


def _cells(pts):
    return [(int(x // CELL), int(y // CELL)) for x, y in pts]


def test_route_goes_round_a_wall_and_then_round_the_line_it_left():
    r = Router(200, 200)
    r.add_rect((100, 0, 100, 150))  # a wall from the top edge down
    a, b = _node("a", 45, 45), _node("b", 165, 45)
    assert _cells(r.route(a, b, None)) == [(4, 4), (4, 16), (16, 16), (16, 4)]
    again = r.route(_node("c", 45, 45), _node("d", 165, 45), None)  # other molecules: not on top of the first line
    assert _cells(again) == [(4, 4), (3, 4), (3, 17), (17, 17), (17, 4), (16, 4)]


def test_route_from_a_port_off_the_grid_and_shut_in():
    r = Router(100, 100)
    a, b = _node("a", 25, 25), _node("b", 75, 25)
    assert _cells(r.route(a, b, None, sp=(-5, 25, 0))) == [(-1, 2), (7, 2)]  # a port just off the left edge
    r.add_rect((50, 0, 50, 120))
    assert r.route(a, b, None) is None
