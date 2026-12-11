"""fixture_cand.py <tree>: every candidate the ranker scores for the fixture (style, order, tiers, score, overlaps)."""
import json
import sys

tree = sys.argv[1]
sys.path.insert(0, tree + "/src")
from t2pw.vision import diagram as dg  # noqa: E402

ir = json.load(open("C:/t/oq/OQ-60/tests/data/vision/diagram/ir_reaction_transport.json", encoding="utf-8"))
for s, order, t, svg, m, lay, q, score in dg.candidates(ir):
    print(tree[-6:], s, order, t, "score", round(score, 2), "node_overlaps", q.get("node_overlaps"), "crossings", q.get("crossings"), "W", round(lay["W"]), "H", round(lay["H"]))
