import json, sys
col = json.load(open(sys.argv[1], encoding="utf-8")); cl = json.load(open(sys.argv[2], encoding="utf-8")); key = sys.argv[3]
by = {(r["file"], r["i"]): r for r in col}
seen = set()
for it in cl:
    lv = it["levels"].get(key)
    if not lv or lv == "name": continue
    r = by[(it["file"], it["i"])]
    k = (r["name"], r["pathbank_id"])
    if k in seen: continue
    seen.add(k)
    pid = r["pathbank_id"]
    cs = [(c["pathbank_compound_id"], c.get("short_name"), c.get("score")) for c in r["candidates"]]
    inc = [c for c in cs if str(c[0]) == str(pid)]
    print(lv, "|", r["name"], "|", pid, "|", r["db_status"], r["rule"], (r["resolution"] or {}).get("status"), (r["resolution"] or {}).get("order_step"), (r["resolution"] or {}).get("issue"), "| meta_pid", r["meta_pid"], "| rn", r["resolved_name"], "| ncand", len(cs), "pid_in", inc, "| syn", r["synonyms"][:3])
