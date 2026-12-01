"""List the ambiguous-bucket records (written PathBank id the mapping did not stamp) with verdict and context."""
import json, sys, collections
A = "C:/t/vis18/docs/webserver/evidence/VIS-13/audit/"
col = json.load(open(A + "collect_base.json", encoding="utf-8"))
aud = json.load(open(A + "audit_base.json", encoding="utf-8"))
v = {(a["file"], a["compound"], a["id"]): a["verdict"] for a in aud if a["id_type"] == "pathbank"}
names = set(sys.argv[1:])
c = collections.Counter()
for r in col:
    if not r["pathbank_id"]:
        continue
    res = r["resolution"] or {}
    if res.get("status") == "matched" or str(r["meta_pid"] or "") == str(r["pathbank_id"]):
        continue
    vv = v[(r["file"], r["name"], str(r["pathbank_id"]))]
    c[vv] += 1
    if names and r["name"] not in names and "ALL" not in names:
        continue
    print(json.dumps({"file": r["file"], "name": r["name"], "ir_name": r["ir_name"], "pid": r["pathbank_id"], "v": vv,
                      "status": res.get("status"), "rule": r["rule"], "syn": r["synonyms"][:6], "ids": r["ids"],
                      "mapped": r["mapped_ids"], "db_row_name": r["db_row_name"],
                      "cands": [(x["pathbank_compound_id"], x["name"], x["short_name"], x["score"]) for x in r["candidates"][:4]]},
                     ensure_ascii=False))
print(c)
