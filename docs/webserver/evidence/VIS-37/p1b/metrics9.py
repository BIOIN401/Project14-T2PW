"""metrics9.py <tree src> <ir|adapter> <out json> [slug ...]: kit metrics (same method as drawkit_v34.one) per style for the 9 pathways.
ir: the drawing model is the PWML IR of generate's own export (the base drawing). adapter: drawing_model.from_payload(kept)."""
import json
import re
import sys
import time
import traceback
from pathlib import Path
import xml.etree.ElementTree as ET

src, mode, outp = sys.argv[1], sys.argv[2], Path(sys.argv[3])
only = sys.argv[4:]
sys.path.insert(0, src)
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision import diagram as D  # noqa: E402
from t2pw.vision.diagram import metrics as M  # noqa: E402
from t2pw.vision.checks import layout_metrics as LM  # noqa: E402
from t2pw.vision.checks.layout_metrics import svg_layout_metrics, layout_score  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

SL = ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste", "furochromone", "ent-item6"]
STYLES = (("auto", None), ("bands", "bands"), ("cell", "cell"), ("spine", "spine"))


def parse_edges(svg):  # drawkit_v34.parse, edges only
    root = ET.fromstring(svg)
    view_ = next((g for g in root.iter() if LM._local(g) == "g" and "view-core" in LM._classes(g)), root)
    edges = []
    for g in view_.iter():
        if LM._local(g) == "g" and "edges" in LM._classes(g):
            for p in g:
                if LM._local(p) == "path" and "e" in LM._classes(p):
                    pts = LM._svg_path_points(p.get("d") or "")
                    if len(pts) > 1:
                        edges.append((pts, [c for c in LM._classes(p) if c != "e"]))
    return edges


def one(ir, style):
    st, svg, m, lay = D._draw(ir, style)
    svg = re.sub(r"(<svg [^>]*>)", lambda mm: mm.group(1) + "<style>" + D._css() + "</style>", svg, count=1)
    q = svg_layout_metrics(svg)
    mm = M.model_metrics(m)
    try:
        sc = D.selfcheck(ir, svg)
    except Exception as e:  # noqa: BLE001
        sc = {"ok": False, "failures": ["selfcheck error: %r" % e]}
    edges = parse_edges(svg)
    back = sum(1 for pts, cl in edges if "prod" in cl and pts[-1][0] < pts[0][0] - 30)
    prods = sum(1 for pts, cl in edges if "prod" in cl)
    return dict(style_drawn=st, W=round(lay["W"]), H=round(lay["H"]), crossings=mm["crossings"], backward_products=back, products=prods,
                node_overlaps=q.get("node_overlaps"), selfcheck_ok=bool(sc.get("ok")), selfcheck_failures=sc.get("failures", []),
                layout_score=layout_score(q), labels_truncated=q.get("labels_truncated"), edge_length=q.get("edge_length"),
                nodes=len(m.nodes), edges=len(m.edges), comps=sum(1 for c in m.comps.values() if c["nodes"]),
                same_place=sum(1 for e in m.edges if getattr(e, "noop", False)))


res = {}
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
for s in (only or SL):
    d = Path("C:/t/vis-pw12-work/item6/d1203/ent-item6" if s == "ent-item6" else "C:/t/vis-pw12-work/show/d1203/" + s)
    big = build_big_payload(json.load(open(d / "final_payload.json", encoding="utf-8")))
    rep = json.load(open(d / "replay.json", encoding="utf-8"))
    rd = rep.get("run_dir")
    export = G.export_options_from_run(rd) if rd and Path(rd).is_dir() else None
    v = view(big, DEFAULT)
    opts = dict(export or {})
    if mode == "ir":
        xml, ir, err = G._export_pwml(v, opts)
        if xml is None:
            res[s] = {"error": err}
            continue
    else:
        from t2pw.service.final_payload import effective_pathway_name
        from t2pw.vision.drawing_model import from_payload
        kept = G._kept(v, opts)
        ir, _rep = from_payload(kept, effective_pathway_name(kept, opts.get("pathway_name", "Generated Pathway")))
    res[s] = {"auto_pick": None, "styles": {}}
    for name, style in STYLES:
        t0 = time.time()
        try:
            r = one(ir, style)
        except Exception as e:  # noqa: BLE001
            r = {"error": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc()[-600:]}
        r["seconds"] = round(time.time() - t0, 1)
        res[s]["styles"][name] = r
    print(s, {k: (v_.get("crossings"), v_.get("node_overlaps"), v_.get("layout_score")) for k, v_ in res[s]["styles"].items()}, flush=True)
outp.parent.mkdir(parents=True, exist_ok=True)
outp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
