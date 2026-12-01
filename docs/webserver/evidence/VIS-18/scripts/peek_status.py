"""Cross-tab db_status / resolution status / bucket membership over the VIS-13 collected records."""
import json, collections
A = "C:/t/vis18/docs/webserver/evidence/VIS-13/audit/"
col = json.load(open(A + "collect_base.json", encoding="utf-8"))
aud = json.load(open(A + "audit_base.json", encoding="utf-8"))
v = {(a["file"], a["compound"], a["id"]): a["verdict"] for a in aud if a["id_type"] == "pathbank"}
c = collections.Counter()
for r in col:
    if not r["pathbank_id"]:
        continue
    res = r["resolution"] or {}
    bucket = not (res.get("status") == "matched" or str(r["meta_pid"] or "") == str(r["pathbank_id"]))
    candids = [str(x["pathbank_compound_id"]) for x in r["candidates"]]
    pos = candids.index(str(r["pathbank_id"])) if str(r["pathbank_id"]) in candids else -1
    c[(bucket, r["db_status"], res.get("status"), "cand%d" % pos, v[(r["file"], r["name"], str(r["pathbank_id"]))])] += 1
for k in sorted(c, key=str):
    print(k, c[k])
