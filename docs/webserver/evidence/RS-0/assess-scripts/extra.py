"""Extra readability counts the shipped metrics do not take (assessment only)."""
import json, glob, math, sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0, "C:/t/night1202/src")
from t2pw.vision.checks import layout_metrics as LM
sys.stdout.reconfigure(encoding="utf-8")

def parse(svg):
    root = ET.fromstring(svg)
    view = next((g for g in root.iter() if LM._local(g) == "g" and "view-core" in LM._classes(g)), root)
    edges, nodes, bands = [], [], []
    for g in view.iter():
        if LM._local(g) != "g":
            continue
        cl = LM._classes(g)
        if "edges" in cl:
            for p in g:
                if LM._local(p) == "path" and "e" in LM._classes(p):
                    pts = LM._svg_path_points(p.get("d") or "")
                    if len(pts) > 1:
                        edges.append((pts, [c for c in LM._classes(p) if c != "e"], p.attrib))
        elif "nodes" in cl:
            for n in g:
                b = LM._svg_box(n) if LM._local(n) == "g" else None
                if b:
                    nodes.append((LM._classes(n), n.attrib, b))
        if ("band" in cl or "lane" in cl) and "nolane" not in cl:
            r = next((s for s in g if LM._local(s) == "rect" and "bg" in LM._classes(s)), None)
            if r is not None:
                x, y, w, h = (float(r.get(k) or 0) for k in ("x", "y", "width", "height"))
                bands.append((x, y, x + w, y + h))
    return edges, nodes, bands

def segs(pts):
    for p, q in zip(pts, pts[1:]):
        if abs(p[1] - q[1]) < 0.5 and abs(p[0] - q[0]) > 0.5:
            yield ("h", p[1], min(p[0], q[0]), max(p[0], q[0]))
        elif abs(p[0] - q[0]) < 0.5 and abs(p[1] - q[1]) > 0.5:
            yield ("v", p[0], min(p[1], q[1]), max(p[1], q[1]))

def near(p, b, d=6):
    return LM._dist_to_rect(p, b) <= d

def measure(svg):
    edges, nodes, bands = parse(svg)
    ends = []
    for pts, cl, at in edges:
        ends.append({i for i, n in enumerate(nodes) if near(pts[0], n[2]) or near(pts[-1], n[2])})
    # near-parallel: two edges, no common end node, parallel segments 1.5..8 px apart overlapping >= 20 px
    S = [list(segs(e[0])) for e in edges]
    close, shared = set(), set()
    for i, j in combinations(range(len(edges)), 2):
        for a in S[i]:
            for b in S[j]:
                if a[0] == b[0] and 1.5 <= abs(a[1] - b[1]) <= 12 and min(a[3], b[3]) - max(a[2], b[2]) >= 30:
                    (shared if ends[i] & ends[j] else close).add((i, j)); break
            else:
                continue
            break
    # arrowhead pile-up: >=2 product/xout edges whose tips land within 12 px of each other on one node
    tips = defaultdict(list)
    for k, (pts, cl, at) in enumerate(edges):
        if any(c in cl for c in ("prod", "xout")):
            tgt = [i for i, n in enumerate(nodes) if near(pts[-1], n[2])]
            for t in tgt:
                tips[t].append(pts[-1])
    pile = sum(1 for t, ps in tips.items() for a, b in combinations(ps, 2) if math.dist(a, b) < 12)
    # backward product arrows (tip left of start by > 30 px, horizontal final segment)
    back = sum(1 for pts, cl, at in edges if "prod" in cl and pts[-1][0] < pts[0][0] - 30)
    prods = sum(1 for pts, cl, at in edges if "prod" in cl)
    # lines grazing a foreign node: within 4 px of a box it does not end on (but not through it)
    graze = 0
    for k, (pts, cl, at) in enumerate(edges):
        for i, n in enumerate(nodes):
            if i in ends[k]:
                continue
            b = n[2]; g = (b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4)
            if any(LM._seg_hits_rect(p, q, g) for p, q in zip(pts, pts[1:])) and not any(LM._seg_hits_rect(p, q, b) for p, q in zip(pts, pts[1:])):
                graze += 1
    # non-transport edges that leave their band (span >1 band vertically)
    def band_of(p):
        return next((k for k, b in enumerate(bands) if b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]), None)
    crossband = sum(1 for pts, cl, at in edges if not any(c in cl for c in ("xin", "xout")) and bands and band_of(pts[0]) != band_of(pts[-1]))
    kinds = defaultdict(int)
    for pts, cl, at in edges:
        kinds[cl[0] if cl else "?"] += 1
    longest = max((LM._plen(e[0]) for e in edges), default=0)
    return dict(near_parallel=len(close), near_parallel_shared_end=len(shared), arrow_pileups=pile, backward_products=back, products=prods, grazes=graze,
                crossband_nontransport=crossband, longest_edge=round(longest), edge_kinds=dict(kinds), nodes=len(nodes))

out = {}
for d in sorted(glob.glob("C:/t/draw1203/web/*/")):
    slug = Path(d).name
    out[slug] = {s: measure(Path(d, s + ".svg").read_text(encoding="utf-8")) for s in ("auto", "bands", "cell", "spine")}
    for s, r in out[slug].items():
        print(slug, s, r)
Path("C:/t/draw1203/assess/extra_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
