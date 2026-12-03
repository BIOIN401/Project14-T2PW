import json, glob, sys
sys.path.insert(0, "C:/t/night1202/src")
from pathlib import Path
from t2pw.vision.checks.layout_metrics import svg_layout_metrics, layout_score
KEYS = ["crossings","edge_overlaps","node_edge_overlaps","label_collisions","edges_through_labels","long_edges","edge_length","non_straight","empty_bands","sparse_bands","duplicate_names","repeated_captions","node_overlaps","labels_truncated","aspect_ratio"]
out = {}
for d in sorted(glob.glob("C:/t/draw1203/web/*/")):
    slug = Path(d).name
    out[slug] = {}
    for s in ("auto","bands","cell","spine"):
        svg = Path(d, s + ".svg").read_text(encoding="utf-8")
        q = svg_layout_metrics(svg)
        q["score"] = layout_score(q)
        out[slug][s] = q
        print(slug, s, "score=%s" % q["score"], " ".join("%s=%s" % (k, q.get(k)) for k in KEYS if k in q))
    print("   all keys:", sorted(q.keys()))
Path("C:/t/draw1203/assess/svg_metrics.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
