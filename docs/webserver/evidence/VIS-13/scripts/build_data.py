"""Build the candidate data file offline from the saved SELECTs (all_compounds.json, curated_ids.json) with the worktree's
refresh_short_names.build(). usage: build_data.py OUT.json"""
import json, sys, importlib.util
spec = importlib.util.spec_from_file_location("rsn", "C:/t/vis13/src/t2pw/mapping/refresh_short_names.py")
m = importlib.util.module_from_spec(spec); sys.path.insert(0, "C:/t/vis13/src"); spec.loader.exec_module(m)
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
cur = json.load(open("C:/t/vis13-work/r1/curated_ids.json"))
d = m.build(rows, cur)
print({k: len(v) for k, v in d.items()})
json.dump(d, open(sys.argv[1], "w"), separators=(",", ":"))
