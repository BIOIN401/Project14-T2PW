import json
d = "C:/t/vis-runs/scratch/oq/OQ-15/"
a = json.load(open(d + "legrows_base.json"))
b = json.load(open(d + "legrows_head.json"))
for k in a:
    x, y = a[k], b[k]
    if x == y:
        continue
    print("== ", k)
    if "stop" in x or "stop" in y:
        print("  base stop:", x.get("stop"), x.get("detail"))
        print("  head stop:", y.get("stop"), y.get("detail"))
    if "rows" in x and "rows" in y:
        for r, s in zip(x["rows"], y["rows"]):
            if r != s:
                print("  ROW", r["name"])
                for f in r:
                    if r[f] != s.get(f):
                        print("     %s: %r -> %r" % (f, r[f], s.get(f)))
