"""Debug (OQ-50m3 risk 1): print every stub pair that overlaps in the crowded fixture, by stage of draw_view. Usage: r3_stubs.py <tree>"""
import sys
tree = sys.argv[1]
sys.path.insert(0, tree + "/src")
sys.path.insert(0, tree + "/tests")
from t2pw.vision.diagram import render as R
import test_oq_60_drawing_completeness as T

orig_un, orig_cl = R.unoverlap, R.clear_stub_slots


def show(tag, nodes):
    hits = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:] if R._hit(a, b)]
    print(tag, [(a.label, a.side, round(a.x, 1), round(a.y, 1), b.label, b.side, round(b.x, 1), round(b.y, 1)) for a, b in hits])


def un(nodes):
    show("before unoverlap", nodes)
    orig_un(nodes)
    show("after unoverlap", nodes)


def cl(nodes):
    orig_cl(nodes)
    show("after clear_stub_slots", nodes)


R.unoverlap, R.clear_stub_slots = un, cl
dm, rep, svg, root = T.draw(T._crowded())
from t2pw.vision import diagram
print(diagram.selfcheck(dm, svg)["failures"])
