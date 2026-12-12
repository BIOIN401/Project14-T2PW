"""cand_art.py <tree> <slug>: every candidate the auto ranker scores for a study pathway (kit payload, as the kit builds it)."""
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
tree, slug = sys.argv[1:3]
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
RD = {"artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict", "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict"}[slug]
rd = "C:/t/vis-runs/new1203-out/legs/" + RD
from t2pw.vision import diagram as dg  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

fm = json.loads(Path("C:/t/vis-runs/out/oq/oq60-khead3/%s/final_payload.json" % slug).read_text(encoding="utf-8"))
big = build_big_payload(fm)
export = G.export_options_from_run(rd)
kept = G._kept(view(big, DEFAULT), export)
dm, rep = G._dm(kept, export)
best = None
for s, order, t, svg, m, lay, q, score in dg.candidates(dm):
    print(tree[-6:], s, order, "tiers", t, "score", round(score, 2), "ovl", q.get("node_overlaps"), "cross", q.get("crossings"), "W", round(lay["W"]), "H", round(lay["H"]))
    if best is None or score < best[0]:
        best = (score, s, order, t)
print("BEST", best)
