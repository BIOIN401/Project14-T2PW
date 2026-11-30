import json, re, sys
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _same_compound_name
col = json.load(open(sys.argv[1], encoding="utf-8")); cl = json.load(open(sys.argv[2], encoding="utf-8")); db = json.load(open(sys.argv[3], encoding="utf-8"))
by = {(r["file"], r["i"]): r for r in col}
def variants(n):
    n = (n or "").strip(); out = {n}
    m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", n)
    if m: out |= {m.group(1), m.group(2)}
    return [x for x in out if x]
seen=set()
for it in cl:
    lv = it["levels"].get("pathbank")
    if not lv or lv == "name": continue
    r = by[(it["file"], it["i"])]
    if (r["name"], r["pathbank_id"]) in seen: continue
    seen.add((r["name"], r["pathbank_id"]))
    row = db["by_id"][str(r["pathbank_id"])]
    theirs = [row["name"]] + [s for s in (row.get("synonyms") or "").split(";") if s.strip()]
    hit = [t for o in variants(r["name"]) for t in theirs if _same_compound_name(o, t)]
    print(r["name"], "|", row["name"], "| syn-confirm:", hit[:2], "| nsyn", len(theirs)-1)
