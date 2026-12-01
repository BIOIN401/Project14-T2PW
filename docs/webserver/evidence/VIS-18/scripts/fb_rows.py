"""List fallback-id rows of a final_mapped.json and the confirmation verdict (head code). usage: fb_rows.py SRC FILE"""
import json, sys
sys.path.insert(0, sys.argv[1])
from t2pw.mapping import compound_confirm as cc
for r in json.load(open(sys.argv[2], encoding="utf-8"))["entities"]["compounds"]:
    pid = next((cc._to_int(r.get(k)) for k in ("pw_compound_id", "pathbank_compound_id", "pathwhiz_id") if cc._to_int(r.get(k))), None)
    cand = cc.fallback_candidate(r, pid)
    if cand is not None:
        print(json.dumps({"name": r.get("name"), "pid": pid, "cand": cand.get("name"), "ids": cand.get("mapped_ids"),
                          "rec": {k: r.get(k) for k in ("kegg_id", "chebi_id", "hmdb_id")}, "mapped": r.get("mapped_ids"),
                          "why": cc.confirm_candidate(r, cand)}, ensure_ascii=False))
