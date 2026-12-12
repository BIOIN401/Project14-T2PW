import sys, os, json
tree, slug = sys.argv[1:3]
sys.path.insert(0, tree + "/src"); os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.vision import diagram as D
dm = json.load(open("C:/t/vis-runs/scratch/oq/OQ-76/rv1/out/b5460/%s/dm.json" % slug, encoding="utf-8"))
for s, o, t, svg, m, lay, q, sc in D.candidates(dm):
    print(s, o, t, round(sc, 2), {k: v for k, v in q.items() if v and k in ("crossings", "label_overlaps", "tag_overlaps", "node_overlaps", "backward_products", "aspect_ratio", "text_overlaps")}, flush=True)
