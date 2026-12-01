"""Stamped PathBank ids by the mapping's rule / order step, and what confirm_candidate (with PathBank synonyms, as a new
run would hold them) says about the stamped candidate: would gating map_compound's relaxed-fuzzy 'mapped' branch lose any?"""
import collections, json, os, sys
sys.path.insert(0, os.environ.get("T18SRC", "C:/t/vis18/src"))
from t2pw.mapping import compound_confirm as cc

A = "C:/t/vis18/docs/webserver/evidence/VIS-13/audit/"
col = json.load(open(A + "collect_base.json", encoding="utf-8"))
aud = json.load(open(A + "audit_base.json", encoding="utf-8"))
v = {(a["file"], a["compound"], a["id"]): a["verdict"] for a in aud if a["id_type"] == "pathbank"}
allc = {str(r["id"]): r for r in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))}
c = collections.Counter()
ex = collections.defaultdict(set)
for r in col:
    if not r["pathbank_id"]:
        continue
    res = r["resolution"] or {}
    c[(r["rule"], res.get("status"), res.get("order_step"))] += 1
    if r["rule"] == "db_top_candidate_relaxed" or (res.get("status") == "matched" and res.get("order_step") == "high_confidence_fuzzy"):
        row = allc.get(str(r["pathbank_id"])) or {}
        cand = {"pathbank_compound_id": r["pathbank_id"], "name": row.get("name"), "synonyms": row.get("synonyms") or "",
                "mapped_ids": {"kegg": row.get("kegg_id"), "chebi": row.get("chebi_id"), "hmdb": row.get("hmdb_id")}}
        rec = {"name": r["ir_name"], "synonyms": r["synonyms"], "mapped_ids": r["mapped_ids"]}
        why = cc.confirm_candidate(rec, cand)
        vv = v[(r["file"], r["name"], str(r["pathbank_id"]))]
        ex[(why or "REFUSED", vv)].add((r["name"], row.get("name")))
for k in sorted(c, key=str):
    print(k, c[k])
print("== relaxed fuzzy, confirm with synonyms")
for k in sorted(ex):
    print(k, len(ex[k]), sorted(ex[k])[:20])
