"""Shape of VIS-13's saved PathBank compound SELECT, and rows for given ids."""
import json, sys
d = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
print(type(d), list(d.keys())[:5] if isinstance(d, dict) else len(d))
rows = d if isinstance(d, list) else d.get("rows") or d.get("by_id") or d
if isinstance(rows, dict):
    it = list(rows.items())[:1]
    print(it)
    get = lambda i: rows.get(str(i))
else:
    print(rows[0])
    idx = {str(r.get("id")): r for r in rows}
    get = lambda i: idx.get(str(i))
for i in sys.argv[1:]:
    print(json.dumps(get(i), ensure_ascii=False)[:1500])
