import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
leg = "runs_verify/2026-08-25_1216/papers/PMC12856317/strict/final_mapped.json"
p = json.load(open("C:/t/oq/OQ-15/" + leg, encoding="utf-8"))
for r in p["entities"]["compounds"]:
    if r.get("name") == "pyridoxal 5-phosphate":
        m = r["mapping_meta"]
        print(json.dumps({k: v for k, v in r.items() if k != "mapping_meta"}, indent=1)[:1500])
        print(json.dumps({k: v for k, v in m.items() if k != "candidates"}, indent=1)[:2500])
