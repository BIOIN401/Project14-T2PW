import json, sys
sys.path.insert(0, "C:/t/vr2-44/src")
from t2pw.vision.payload import build_big_payload
d = json.load(open("C:/t/vis-pw12-work/show/d1203/lipid-a/final_payload.json", encoding="utf-8"))
big = build_big_payload(d)
rows = (big.get("entities") or {}).get("compounds") or d.get("entities", {}).get("compounds") or []
src = d.get("entities", {}).get("compounds") or rows
for i, r in enumerate(src):
    n = (r.get("name") or "")
    if "diacylglucosamine" in n.lower() or any("diacylglucosamine" in str(s).lower() for s in (r.get("synonyms") or [])):
        print(i, json.dumps({k: v for k, v in r.items() if k in ("name", "synonyms", "chebi_id", "kegg_id", "hmdb_id", "mapped_ids", "db_id", "pathbank_compound_id", "raw_name", "short_name", "common_name", "class")}, ensure_ascii=False))
for rx in (d.get("processes", {}).get("reactions") or []):
    t = json.dumps(rx, ensure_ascii=False)
    if "diacylglucosamine" in t.lower():
        print("RX", rx.get("name"), rx.get("inputs"), "->", rx.get("outputs"))
