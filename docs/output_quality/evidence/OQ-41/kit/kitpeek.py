import json, sys
base = "C:/t/vis-runs/out/oq/oq41-kit2-on/"
c = json.load(open(base + "urea_cycle/checks.json", encoding="utf-8"))
items = c if isinstance(c, list) else c.get("findings") or c.get("checks") or []
if isinstance(c, dict) and not items:
    for k, v in c.items():
        if isinstance(v, list):
            items = v
            break
for f in items:
    if isinstance(f, dict) and str(f.get("check", "")).startswith("invariants:duplicate_step"):
        print(json.dumps(f)[:700])
print("--- artemisinin reversible in payload")
p = json.load(open(base + "artemisinin/final_payload.json", encoding="utf-8"))
for r in p.get("processes", {}).get("reactions", []):
    if r.get("reversible") or r.get("direction"):
        print(r.get("name") or r.get("id"), r.get("reversible"), r.get("direction"))
