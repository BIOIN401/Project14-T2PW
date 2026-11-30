import json, sys, collections
res = json.load(open(sys.argv[1], encoding="utf-8")); key = sys.argv[2]
g = collections.defaultdict(list)
for it in res:
    lv = it["levels"].get(key)
    if lv and lv != "name":
        r = it["records"][key]
        g[(lv, it["name"], str(r.get("id")), str(r.get("name") or r.get("pb_rows")), str(r.get("short") or ""))].append(it["file"])
for k in sorted(g): print(len(g[k]), " | ".join(k), "|", ",".join(sorted(set(g[k])))[:80])
