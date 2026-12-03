import sys
sys.path.insert(0, "C:/t/night1202/src")
import xml.etree.ElementTree as ET
from t2pw.vision.checks import layout_metrics as LM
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
