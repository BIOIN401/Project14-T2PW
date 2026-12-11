"""ringcmp.py <ir.json> [outdir]: loops, ring_pick, the best ordinary candidate, and each ring shape's numbers WITHOUT the gate (and the gate's verdict)."""
import json
import os
import re
import sys
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, os.environ.get("OQ_TREE", "C:/t/oq/OQ-61") + "/src")
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision import diagram as D  # noqa: E402
from t2pw.vision.checks.layout_metrics import svg_layout_metrics  # noqa: E402
from t2pw.vision.diagram import render as R  # noqa: E402

ir = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
m = R.build(ir)
loops = R.find_loops(m)
print("loops:", [[str(j.label) for j in L["steps"]] for L in loops])
plan, why = R.ring_pick(m)
print("ring_pick:", bool(plan), why)
rows = [r for r in D.candidates(ir, None) if r[0] != "ring"]
best = min(rows, key=lambda r: r[7])
print("best ordinary:", best[0], best[1], best[2], "score", round(best[7], 1), "cross", best[6]["crossings"], "back", best[6]["backward_products"], "W", round(best[5]["W"]), "H", round(best[5]["H"]))
css = "<style>" + D._css() + "</style>"
if plan:
    for shape in R.RING_SHAPES:
        try:
            svg, mm, lay = R.render(ir, "ring", "b", order=shape)
        except Exception as e:  # noqa: BLE001
            print("ring", shape, "FAILED", repr(e))
            continue
        q = svg_layout_metrics(svg)
        other = R.checks(mm.full)["node_overlaps"] if getattr(mm, "full", None) is not None else 0
        sc = D._score(q, mm, lay, other)
        fails = len(D.check_svg(ir, svg))
        print("ring", shape, "score", round(sc, 1), "cross", q["crossings"], "back", q["backward_products"], "over", q["node_overlaps"], "selfcheck_fail", fails,
              "(best", len(D.check_svg(ir, best[3])), ") W", round(lay["W"]), "H", round(lay["H"]), "gate_ok",
              q["crossings"] <= best[6]["crossings"] and q["backward_products"] <= best[6]["backward_products"] and fails <= len(D.check_svg(ir, best[3])))
        if out:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"ring_{shape}.svg").write_text(re.sub(r"(<svg [^>]*>)", lambda x: x.group(1) + css, svg, count=1), encoding="utf-8")
chosen = D._draw(ir)
print("chosen:", chosen[0])
if out:
    (out / "chosen.svg").write_text(re.sub(r"(<svg [^>]*>)", lambda x: x.group(1) + css, chosen[1], count=1), encoding="utf-8")
