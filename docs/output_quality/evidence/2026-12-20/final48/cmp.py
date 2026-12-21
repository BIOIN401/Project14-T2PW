"""Per-row compare of final43 against final36 rescored (job 42 new scorer, new gold), and the heme biliverdin check."""
import json, re, sys
out, base, heme = sys.argv[1], sys.argv[2], sys.argv[3]
b = json.load(open(base, encoding="utf-8"))
rows = {}
for line in open(out, encoding="utf-8"):
    m = re.match(r"\| (\w+) \| [^|]+ \| (\d+)/(\d+) \| [^|]+ \| (\d+) \| (\w+) \|", line)
    if m:
        rows[m[1]] = (int(m[2]), int(m[3]), int(m[4]), m[5] == "yes")
tf = te = 0
for k, (f, g, e, p) in rows.items():
    o = b.get(k, {})
    df, de = f - o.get("found", 0), e - o.get("extra", 0)
    tf += df; te += de
    if df or de or p != o.get("passed"):
        print(f"{k:14} found {o.get('found')}->{f}/{g}  extras {o.get('extra')}->{e}  pass {o.get('passed')}->{p}")
print("base totals", sum(v["found"] for v in b.values()), sum(v["extra"] for v in b.values()), sum(v["passed"] for v in b.values()))
print("delta found", tf, "extras", te)
print("heme gold found_steps with bili:", [s for s in b.get("heme", {}).get("found_steps", {}) if "ili" in s.lower()])
d = json.load(open(heme, encoding="utf-8"))
name = {c["id"]: c["name"] for c in d["compounds"]}
for r in d["reactions"]:
    names = [name.get(x["ref"], x["ref"]) for x in r["inputs"] + r["outputs"]]
    if any("iliverdin" in n or n == "Bilirubin" for n in names):
        print(r["id"], r["status"], " + ".join(name.get(x["ref"], "?") for x in r["inputs"]), "->", " + ".join(name.get(x["ref"], "?") for x in r["outputs"]))
