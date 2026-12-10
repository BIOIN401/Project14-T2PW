import json, sys, collections
from pathlib import Path
d = Path("C:/t/vis-runs/scratch/oq/OQ-40/clean_model_cache_oq40")
rows = []
for f in d.rglob("*"):
    if not f.is_file():
        continue
    try:
        j = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(j, dict):
        continue
    p = j.get("params") or {}
    v = j.get("value")
    if isinstance(p, dict) and "rhea" in str(j.get("url", "")).lower() and isinstance(v, dict) and isinstance(v.get("results"), list):
        rows.append((p.get("query"), p.get("limit"), len(v["results"]), v.get("count"), sorted(k for k in v if k != "results")))
rows.sort(key=lambda r: -r[2])
print(len(rows))
for r in rows[:25]:
    print(r)
print(collections.Counter((r[1], r[2] >= (r[1] or 10**9)) for r in rows))
