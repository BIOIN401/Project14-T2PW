import json, glob, sys
names = set(sys.argv[1].split("|"))
irs = sorted(glob.glob("C:/t/vis-pw12-work/show/v12r/*/pwml_ir.json")) + sorted(glob.glob("C:/t/vis-pw8-work/replay/c12r/ir/*.pwml_ir.json"))
for p in irs:
    ir = json.load(open(p, encoding="utf-8"))
    for r in (ir.get("entities") or {}).get("compounds") or []:
        if r.get("name") in names:
            mm = r.get("mapping_meta") or {}
            print("==", p.split("/")[-2] if "show" in p else p.split("/")[-1], r.get("name"), "pid", r.get("pathbank_compound_id"), "db_status", r.get("db_status"), "rule", mm.get("chosen_rule"), "conf", mm.get("confidence"), "res", mm.get("resolution"), "resolved_name", mm.get("resolved_name"), "pbid_meta", mm.get("pathbank_compound_id"))
            print("   syn", r.get("synonyms"), "ids", r.get("mapped_ids"), "short", r.get("short_name"), "dbrow", bool(r.get("db_row")))
            for c in (mm.get("candidates") or [])[:5]:
                print("   cand", c.get("pathbank_compound_id"), c.get("name"), "|", c.get("short_name"), c.get("score"), c.get("mapped_ids"))
