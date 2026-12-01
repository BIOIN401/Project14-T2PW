"""Print compound rows of a run's final_mapped.json by name (top-level keys + mapping_meta summary). usage: peek_row.py DIR NAME..."""
import json, sys
p = json.load(open(sys.argv[1] + "/final_mapped.json", encoding="utf-8"))
for c in p["entities"]["compounds"]:
    if c.get("name") in sys.argv[2:] or c.get("raw_name") in sys.argv[2:]:
        mm = c.get("mapping_meta") or {}
        print(json.dumps({k: v for k, v in c.items() if k not in ("mapping_meta", "provenance_lineage", "db_match", "db_row")}, ensure_ascii=False)[:1500])
        print("  meta:", json.dumps({k: mm.get(k) for k in ("query", "chosen_rule", "resolution", "pathbank_compound_id", "resolved_name")}, ensure_ascii=False))
        print("  cands:", [(x.get("pathbank_compound_id"), x.get("name")) for x in mm.get("candidates") or []][:5])
        print("  db_row:", json.dumps(c.get("db_row"), ensure_ascii=False)[:300])
