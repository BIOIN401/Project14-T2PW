"""Print the IR compound record for a name from a replay IR json (keys, trimmed)."""
import json, sys
ir = json.load(open(sys.argv[1], encoding="utf-8"))
for r in ir["entities"]["compounds"]:
    if r.get("name") in sys.argv[2:]:
        print(json.dumps({k: v for k, v in r.items()}, ensure_ascii=False, indent=1, default=str)[:5000])
