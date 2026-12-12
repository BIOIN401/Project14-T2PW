"""z11.py TREE SLUG PAYLOAD OUT STYLE : crossings, text boxes covered by a node, text boxes crossed by a line (the router's own obstacle list)."""
import json, sys
tree, slug, payload, out, style = sys.argv[1:6]
sys.path.insert(0, tree + "/src")
from t2pw.vision import diagram, generate as G
from t2pw.vision.diagram import render as R
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
fm = json.load(open(payload, encoding="utf-8"))
big = build_big_payload(fm)
kept = G._kept(view(big, DEFAULT), {})
dm, rep = G._dm(kept, {})
chosen, svg, m, lay = diagram._draw(dm, None if style == "auto" else style)
nodes = list(m.nodes.values())
H, V = [], []
for i, e in enumerate(m.edges):
    for (x0, y0), (x1, y1) in (list(zip(e.pts, e.pts[1:])) if e.pts and len(e.pts) > 1 else []):
        if abs(y0 - y1) < 0.5 and abs(x0 - x1) > 0.5:
            H.append((min(x0, x1), max(x0, x1), y0, i))
        elif abs(x0 - x1) < 0.5 and abs(y0 - y1) > 0.5:
            V.append((min(y0, y1), max(y0, y1), x0, i))
pairs = []
for hx0, hx1, hy, i in H:
    for vy0, vy1, vx, j in V:
        if i != j and hx0 + 1 < vx < hx1 - 1 and vy0 + 1 < hy < vy1 - 1:
            a, b = m.edges[i], m.edges[j]
            pairs.append("[%s] %s>%s  X  [%s] %s>%s" % (a.kind, a.a.label, a.b.label, b.kind, b.a.label, b.b.label))
# step captions only (junction notes): where the badge or note text sits
caps = []
for n in nodes:
    if n.kind != "junction": continue
    py = n.y + n.h / 2 + 1
    for bt in (n.merge_note, n.note):
        if bt:
            caps.append((bt, (n.x - n.w / 2, py, n.x - n.w / 2 + R.tw(bt, True) + 10, py + 14)))
            py += 15
covered, crossed = [], []
for bt, (x0, y0, x1, y1) in caps:
    for o in nodes:
        if o.kind == "junction": continue
        a = o.rect()
        ov = max(0, min(x1, a[2]) - max(x0, a[0])) * max(0, min(y1, a[3]) - max(y0, a[1]))
        if ov > 0 and ov / ((x1 - x0) * (y1 - y0)) > 0.1:
            covered.append("%r covered %.0f%% by %s %r" % (bt, 100 * ov / ((x1 - x0) * (y1 - y0)), o.kind, o.label))
    for hx0, hx1, hy, i in H:
        if y0 < hy < y1 and hx0 < x1 and hx1 > x0:
            e = m.edges[i]; crossed.append("%r crossed by [%s] %s>%s" % (bt, e.kind, e.a.label, e.b.label))
    for vy0, vy1, vx, j in V:
        if x0 < vx < x1 and vy0 < y1 and vy1 > y0:
            e = m.edges[j]; crossed.append("%r crossed by [%s] %s>%s" % (bt, e.kind, e.a.label, e.b.label))
json.dump({"style": chosen, "crossings": len(pairs), "pairs": sorted(pairs), "covered": sorted(covered), "crossed": sorted(crossed)}, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(slug, chosen, "crossings", len(pairs), "covered", len(covered), "crossed", len(crossed))
