"""Summarise remap_diff's sanity section: compound <id>s that differ between the stored replay and the base remap,
split into local-id renumbering (both >= 20000) and PathBank id differences. usage: sanity_summary.py DIFF.json"""
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
local = pb = 0
for s in d["sanity"]:
    for name, a, b in s["id_diffs"]:
        if int(a) >= 20000 and int(b) >= 20000:
            local += 1
        else:
            pb += 1
            print(s["file"], name, "stored", a, "base-remap", b)
print("files differing", len(d["sanity"]), "local renumbering", local, "pathbank-level", pb)
