"""Print the WRONG_SHORT_NAME constant (id -> eye verdict) from verdicts.json, for refresh_short_names.py. usage: gen_const.py VERDICTS.json"""
import json, sys
V = json.load(open(sys.argv[1], encoding="utf-8"))
rows = {int(r["id"]): r for r in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))}
items = sorted((int(i), v["why"]) for i, v in V.items() if v["verdict"] == "wrong")
print("WRONG_SHORT_NAME = {")
for i, why in items:
    name = rows[i]["name"].strip().encode("ascii", "replace").decode().replace("?", "")
    short = rows[i]["short_name"]
    print(f"    {i}: \"{short} -> {name[:40]}: {why}\",".encode("ascii", "replace").decode().replace("?", ""))
print("}")
print(len(items), file=sys.stderr)
