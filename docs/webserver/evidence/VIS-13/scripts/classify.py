"""VIS-13 audit step 3: per written compound id, does the id's database record name the same compound?
Agreement = the writer's VIS-9 name rule (_same_compound_name) between our written name and the record's name or one
of its PathBank synonyms ('name'); else one of our IR synonyms ('syn'); else our name equals only the record's PathBank
short_name ('short'); else 'none'. External ids are read against every PathBank row carrying the same id; no such row
-> 'unknown'. usage: classify.py COLLECT.json DBROWS.json OUT.json"""
import json, sys, collections
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _same_compound_name
rows = json.load(open(sys.argv[1], encoding="utf-8")); db = json.load(open(sys.argv[2], encoding="utf-8"))
EXT = ["hmdb-id", "kegg-id", "chebi-id", "pubchem-cid", "cas"]

def names_of(r):
    out = [r.get("name")] + [s for s in (r.get("synonyms") or "").split(";")]
    return [x.strip() for x in out if x and x.strip()]

def level(rec, dbrows):
    if not dbrows:
        return "unknown"
    ours = [rec["name"], rec["ir_name"]]
    theirs = [n for r in dbrows for n in names_of(r)]
    if any(_same_compound_name(o, t) for o in ours if o for t in theirs):
        return "name"
    if any(_same_compound_name(o, t) for o in rec["synonyms"] if o for t in theirs):
        return "syn"
    if any((rec["name"] or "").casefold() == (r.get("short_name") or "").casefold() for r in dbrows):
        return "short"
    return "none"

res = []
cnt = collections.Counter()
for rec in rows:
    item = {"file": rec["file"], "i": rec["i"], "name": rec["name"], "levels": {}, "records": {}}
    if rec["pathbank_id"]:
        r = db["by_id"].get(str(rec["pathbank_id"]))
        item["levels"]["pathbank"] = level(rec, [r] if r else [])
        item["records"]["pathbank"] = {"id": rec["pathbank_id"], "name": r and r["name"], "short": r and r["short_name"], "formula": r and r["moldb_formula"]}
    for k in EXT:
        v = rec["ids"].get(k)
        if v:
            hits = db["by_ext"].get(k, {}).get(v.replace("CHEBI:", ""), [])
            item["levels"][k] = level(rec, hits)
            item["records"][k] = {"id": v, "pb_rows": [(h["id"], h["name"]) for h in hits][:4]}
    for k, lv in item["levels"].items():
        cnt[(k, lv)] += 1
    res.append(item)
for k in sorted(cnt): print(k, cnt[k])
json.dump(res, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
