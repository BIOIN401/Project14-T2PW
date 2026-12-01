"""Short-name list membership of PathBank ids. usage: lists.py ID..."""
import json, sys
lists = json.load(open("C:/t/vis19/data/pathbank_short_names.json", encoding="utf-8"))
for cid in (int(x) for x in sys.argv[1:]):
    print(cid, [n for n in ("not_synonym", "owned", "shared", "curated", "wrong_short_name") if cid in set(lists.get(n) or [])])
