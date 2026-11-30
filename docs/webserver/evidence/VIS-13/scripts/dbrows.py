"""VIS-13 audit step 2: read-only SELECTs (repo helper PathBankDbResolver, connection settings from the main checkout's
.env, never printed). PathBank compounds rows for every written PathBank id, and every row carrying a written external id.
usage: dbrows.py COLLECT.json OUT.json"""
import json, sys
sys.path.insert(0, "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/src")
from t2pw.mapping.map_ids import PathBankDbResolver
rows = json.load(open(sys.argv[1], encoding="utf-8"))
db = PathBankDbResolver.from_env()
if db is None or not db.available():
    print("NO_DB", getattr(db, "last_error", "")[:0]); sys.exit(2)
COLS = "id, name, short_name, synonyms, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, moldb_formula, moldb_inchikey, pwc_id"
out = {"by_id": {}, "by_ext": {}}
def q(col, vals):
    vals = sorted(set(v for v in vals if v))
    got = []
    for i in range(0, len(vals), 200):
        ch = vals[i:i + 200]
        res = db._query("SELECT %s FROM compounds WHERE %s IN (%s)" % (COLS, col, ", ".join(["%s"] * len(ch))), tuple(ch))
        if getattr(db, "last_error", ""):
            print("QUERY_ERROR on", col); sys.exit(3)
        got += res
    return [{k: (None if v is None else str(v)) for k, v in r.items()} for r in got]
for r in q("id", [int(r["pathbank_id"]) for r in rows if r["pathbank_id"]]):
    out["by_id"][r["id"]] = r
for key, col in (("hmdb-id", "hmdb_id"), ("kegg-id", "kegg_id"), ("chebi-id", "chebi_id"), ("pubchem-cid", "pubchem_cid"), ("cas", "cas")):
    vals = set(r["ids"].get(key) for r in rows if r["ids"].get(key))
    if key == "chebi-id":
        vals |= {"CHEBI:" + v for v in list(vals)}
    hits = q(col, vals)
    out["by_ext"][key] = {}
    for h in hits:
        out["by_ext"][key].setdefault(str(h[col]).replace("CHEBI:", ""), []).append(h)
print("pathbank rows", len(out["by_id"]), {k: len(v) for k, v in out["by_ext"].items()})
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
