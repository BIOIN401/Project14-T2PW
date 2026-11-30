"""Compact copy of dbrows.json for the evidence folder: PathBank rows by id (all columns read), and per external id
only (id, name) of up to 4 PathBank rows carrying it."""
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
out = {"by_id": d["by_id"], "by_ext": {k: {v: [[r["id"], r["name"]] for r in rows[:4]] + ([["...", "%d rows" % len(rows)]] if len(rows) > 4 else []) for v, rows in m.items()} for k, m in d["by_ext"].items()}}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=0, ensure_ascii=False)
