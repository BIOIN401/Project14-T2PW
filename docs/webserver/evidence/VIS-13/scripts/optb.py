"""Option (b) of open question 1: among written PathBank ids the mapping did not stamp, which would a check of our name
("long name (ABBR)" both parts) against the PathBank row's name + synonyms keep, by audit verdict."""
import json, sys, collections
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _same_compound_name, _name_variants
col = json.load(open(sys.argv[1], encoding="utf-8")); aud = json.load(open(sys.argv[2], encoding="utf-8")); db = json.load(open(sys.argv[3], encoding="utf-8"))
v = {(a["file"], a["compound"], a["id"]): a["verdict"] for a in aud if a["id_type"] == "pathbank"}
c = collections.Counter(); ex = collections.defaultdict(set)
for r in col:
    if not r["pathbank_id"]: continue
    res = r["resolution"] or {}
    if res.get("status") == "matched" or str(r["meta_pid"] or "") == str(r["pathbank_id"]): continue
    row = db["by_id"][str(r["pathbank_id"])]
    names = [row["name"]] + [s for s in (row.get("synonyms") or "").split(";") if s.strip()]
    keep = any(_same_compound_name(o, n) for o in _name_variants(r["name"]) for n in names)
    vv = v[(r["file"], r["name"], str(r["pathbank_id"]))]
    c[("kept" if keep else "refused", vv)] += 1; ex[("kept" if keep else "refused", vv)].add(r["name"])
for k in sorted(c): print(k, c[k], sorted(ex[k])[:30])
