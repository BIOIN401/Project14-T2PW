"""Enumerate every candidate (style x order x tiers) of the 9 pathways with the tree's renderer; dump svg metrics.
usage: enum.py <tree> <out.json> [maxtier]"""
import json, sys, time
from pathlib import Path
TREE, OUT = sys.argv[1], sys.argv[2]
MAXT = int(sys.argv[3]) if len(sys.argv) > 3 else 4
sys.path.insert(0, TREE + "/src")
from t2pw.vision.diagram import render as R
from t2pw.vision.checks.layout_metrics import svg_layout_metrics

S = "C:/t/vis-pw12-work/show/d1203/"
PATHS = {k: S + k for k in ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll",
                            "coenzyme-a", "sour-taste", "furochromone"]}
PATHS["ent-item6"] = "C:/t/vis-pw12-work/item6/d1203/ent-item6"
res = {}
for slug, d in PATHS.items():
    ir = json.loads(Path(d, "pwml_ir.json").read_text(encoding="utf-8"))
    res[slug] = {}
    for s in ("bands", "cell", "spine"):
        for order in (("flow", "anat") if s == "bands" else ("flow",)):
            for t in range(1, 1 + (1 if s == "cell" else MAXT)):
                t0 = time.time()
                try:
                    svg, m, lay = R.render(ir, s, "b", tiers=t, order=order)
                    q = svg_layout_metrics(svg)
                except Exception as e:  # noqa: BLE001
                    q = {"error": repr(e)}
                q["W"] = lay["W"] if "error" not in q else 0; res[slug]["%s|%s|%d" % (s, order, t)] = q
                print(slug, s, order, t, q.get("crossings"), q.get("backward_products"), round(time.time() - t0, 1), flush=True)
Path(OUT).write_text(json.dumps(res, indent=1), encoding="utf-8")
