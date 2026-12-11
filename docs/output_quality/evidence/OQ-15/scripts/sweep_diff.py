import json
d = "C:/t/vis-runs/scratch/oq/OQ-15/"
a = json.load(open(d + "sweep_base.json"))
b = json.load(open(d + "sweep_head.json"))
moved = [k for k in a if a[k]["actual"] != b[k]["actual"] or a[k]["stops"] != b[k]["stops"]]
print("legs", len(a), "base!=golden", sum(a[k]["actual"] != a[k]["golden"] for k in a),
      "head!=golden", sum(b[k]["actual"] != b[k]["golden"] for k in b), "moved base->head", len(moved))
for k in moved:
    print(k, a[k]["actual"], "->", b[k]["actual"], a[k]["stops"], "->", b[k]["stops"])
