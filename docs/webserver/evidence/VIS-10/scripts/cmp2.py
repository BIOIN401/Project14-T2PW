import json, os
def load(d):
    r = {}
    for l in open(d + "/results.jsonl", encoding="utf-8"):
        j = json.loads(l); r[os.path.basename(j["file"])] = j
    return r
a = load("C:/t/vis-pw8-work/pw/pb10"); b = load("C:/t/vis-pw8-work/pw/pa10b")
for k in sorted(b):
    x, y = a[k], b[k]
    print(k, "success", x["success"], y["success"], "same_errors", x["errors"] == y["errors"], "same_created", x.get("created") == y.get("created"), "shot_ok", y.get("screenshot_info", {}).get("ok"), y.get("screenshot"))
