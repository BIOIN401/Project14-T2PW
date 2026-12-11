import sys, json, copy
from t2pw.pipeline import process_normalizer as pn
B = "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict/final_mapped.json"
p = json.load(open(B, encoding="utf-8"))
rows = copy.deepcopy(p["entities"]["compounds"])
pn._dedupe_named_rows(rows)
for r in rows:
    if r["name"] in ("7-keto-8-aminopelargonic acid", "dethiobiotin"):
        m = r["mapping_meta"]
        print(r["name"], "TOP-IDS", {k: v for k, v in r.items() if "id" in k.lower() and k != "provenance_lineage" and not isinstance(v, (list,))})
        print("  META-SCALARS", {k: v for k, v in m.items() if isinstance(v, (str, int, float))})
        print("  rejected", m.get("rejected_mapped_ids"))
        print("  full_name", m.get("full_name"))
        print("  admission", json.dumps(m.get("identity_admission"))[:400])
