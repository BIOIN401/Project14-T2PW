"""metrics_all.py <tree src> <out json>: kit metrics per style (adapter drawing) for the 9 + irinotecan + urea_cycle + biotin.
Same method as vis37/p1b/metrics9.py (its `one`), plus the three run dirs read through big_from_run."""
import json
import re
import sys
import time
import traceback
from pathlib import Path

src, outp = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, src)
sys.path.insert(0, "C:/t/vis-runs/scratch/sm-r2/vis44")
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision import diagram as D  # noqa: E402
from t2pw.vision.diagram import metrics as M  # noqa: E402
from t2pw.vision.checks.layout_metrics import svg_layout_metrics, layout_score  # noqa: E402
from t2pw.vision.payload import build_big_payload, big_from_run  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402
from t2pw.service.final_payload import effective_pathway_name  # noqa: E402
from t2pw.vision.drawing_model import from_payload  # noqa: E402

SL = ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste", "furochromone", "ent-item6"]
RUNS = {
    "irinotecan": "C:/t/vis-runs/new1203-out/legs/irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "C:/t/vis-runs/new1203-out/legs/urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "biotin": "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict",
}
STYLES = (("auto", None), ("bands", "bands"), ("cell", "cell"), ("spine", "spine"))


def parse_edges(svg):
    import xml.etree.ElementTree as ET
    from t2pw.vision.checks import layout_metrics as LM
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
    return dict(style_drawn=st, W=round(lay["W"]), H=round(lay["H"]), crossings=mm["crossings"], backward_products=back,
                node_overlaps=q.get("node_overlaps"), selfcheck_ok=bool(sc.get("ok")), selfcheck_failures=sc.get("failures", []),
                layout_score=layout_score(q), nodes=len(m.nodes), edges=len(m.edges))


def pathways():
    for s in SL:
        d = Path("C:/t/vis-pw12-work/item6/d1203/ent-item6" if s == "ent-item6" else "C:/t/vis-pw12-work/show/d1203/" + s)
        big = build_big_payload(json.load(open(d / "final_payload.json", encoding="utf-8")))
        rd = json.load(open(d / "replay.json", encoding="utf-8")).get("run_dir")
        yield s, big, (G.export_options_from_run(rd) if rd and Path(rd).is_dir() else None)
    for s, rd in RUNS.items():
        yield s, big_from_run(rd), G.export_options_from_run(rd)


res = {}
for s, big, export in pathways():
    opts = dict(export or {})
    kept = G._kept(view(big, DEFAULT), opts)
    ir, rep = from_payload(kept, effective_pathway_name(kept, opts.get("pathway_name", "Generated Pathway")))
    res[s] = {"merged_by_synonym": [{k: m[k] for k in ("kept", "merged", "id_differences")} for m in rep.get("merged_by_synonym", [])],
              "compound_nodes_in_model": len(ir["entities"]["compounds"]), "styles": {}}
    for name, style in STYLES:
        t0 = time.time()
        try:
            r = one(ir, style)
        except Exception as e:  # noqa: BLE001
            r = {"error": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc()[-600:]}
        r["seconds"] = round(time.time() - t0, 1)
        res[s]["styles"][name] = r
    print(s, {k: (v.get("nodes"), v.get("crossings"), v.get("node_overlaps"), v.get("layout_score")) for k, v in res[s]["styles"].items()},
          res[s]["merged_by_synonym"], flush=True)
outp.parent.mkdir(parents=True, exist_ok=True)
outp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
