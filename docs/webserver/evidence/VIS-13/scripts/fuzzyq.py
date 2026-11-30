"""Open-question numbers: written PathBank ids that are the top candidate of a mapping that ended ambiguous / fuzzy
(not the id the mapping stamped), by audit verdict, and how many a full-name check (incl. "name (ABBR)") would keep."""
import json, sys, collections, re
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _same_compound_name, _name_variants
col = json.load(open(sys.argv[1], encoding="utf-8")); aud = json.load(open(sys.argv[2], encoding="utf-8"))
v = {(a["file"], a["compound"], a["id"]): a["verdict"] for a in aud if a["id_type"] == "pathbank"}
c = collections.Counter(); ex = collections.defaultdict(set)
for r in col:
    if not r["pathbank_id"]: continue
    res = r["resolution"] or {}
    if res.get("status") == "matched" or str(r["meta_pid"] or "") == str(r["pathbank_id"]): continue
    full = [x["name"] for x in r["candidates"] if str(x["pathbank_compound_id"]) == str(r["pathbank_id"])]
    conf = any(_same_compound_name(o, f) for o in _name_variants(r["name"]) + list(r["synonyms"]) for f in full if f)
    vv = v[(r["file"], r["name"], str(r["pathbank_id"]))]
    c[(res.get("status"), "confirmed" if conf else "unconfirmed", vv)] += 1
    ex[(conf, vv)].add(r["name"])
for k in sorted(c): print(k, c[k])
for k in sorted(ex): print(k, sorted(ex[k]))
