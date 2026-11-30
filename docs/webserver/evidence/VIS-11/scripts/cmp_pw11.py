import json, os
def load(d):
    r = {}
    for l in open(d + "/results.jsonl", encoding="utf-8"):
        j = json.loads(l); r[os.path.basename(j["file"])] = j
    return r
a = load("C:/t/vis-pw8-work/pw/pb11"); b = load("C:/t/vis-pw8-work/pw/pa11")
for k in sorted(a):
    if k in b:
        x, y = a[k], b[k]
        print(k, "success", x["success"], y["success"], "errs", sum(len(v) for v in x["errors"].values()), sum(len(v) for v in y["errors"].values()),
              "same_errors", x["errors"] == y["errors"], "same_created", x.get("created") == y.get("created"))
    else:
        print(k, "NOT IMPORTED in head run")
