"""z17.py TREE SLUG PAYLOAD STYLE : where the caption of a step sits and which edge segments cross it (with the junction's own label)"""
import json, sys
tree, slug, payload, style = sys.argv[1:5]
sys.path.insert(0, tree + "/src")
from t2pw.vision import diagram, generate as G
from t2pw.vision.diagram import render as R
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
kept = G._kept(view(build_big_payload(json.load(open(payload, encoding="utf-8"))), DEFAULT), {})
dm, rep = G._dm(kept, {})
chosen, svg, m, lay = diagram._draw(dm, style)
for n in m.nodes.values():
    if n.kind != "junction": continue
    py = n.y + n.h / 2 + 1
    cross = getattr(n, "cross", "")
    items = [(bt, "n") for bt in (n.merge_note, n.note) if bt]
    if cross: items.append((cross, "c"))
    for bt, k in items:
        if k == "n":
            box = (n.x - n.w / 2, py, n.x - n.w / 2 + R.tw(bt, True) + 10, py + 14); py += 15
        else:
            cw = R.tw(bt, True) / 2 + 3; box = (n.x - cw, py - 1, n.x + cw, py + 11)
        for e in m.edges:
            for (x0, y0), (x1, y1) in zip(e.pts, e.pts[1:]):
                hit = (abs(y0 - y1) < .5 and box[1] < y0 < box[3] and min(x0, x1) < box[2] and max(x0, x1) > box[0]) or (abs(x0 - x1) < .5 and box[0] < x0 < box[2] and min(y0, y1) < box[3] and max(y0, y1) > box[1])
                if hit:
                    own = (e.a is n or e.b is n)
                    print(n.label, bt, [round(v) for v in box], "edge", e.kind, e.a.label, ">", e.b.label, "OWN" if own else "other", [(round(a), round(b)) for a, b in e.pts])
