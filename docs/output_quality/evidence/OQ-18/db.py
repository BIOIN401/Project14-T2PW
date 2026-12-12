"""OQ-18 scratch: SELECT-only read of the PathBank compound rows behind the wrong ChEBI ids. Prints id, name, chebi_id, kegg_id only."""
import sys, json
sys.path.insert(0, "C:/t/oq/OQ-18/src")
from dotenv import load_dotenv
load_dotenv("C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env", override=False)  # read by the library, never printed
from t2pw.mapping.map_ids import PathBankDbResolver

res = PathBankDbResolver.from_env()
print("configured:", res is not None)
rows = json.load(open("C:/t/vis-runs/scratch/oq/OQ-18/collect.json", encoding="utf-8"))
pbids = sorted({r["pb_id"] for r in rows if r["pb_id"]}, key=int)
got_all = {}
for i in range(0, len(pbids), 50):
    chunk = pbids[i:i + 50]
    for g in res._query("SELECT id, name, hmdb_id, kegg_id, chebi_id FROM compounds WHERE id IN (%s)" % ",".join(["%s"] * len(chunk)), tuple(chunk)):
        got_all[str(g["id"])] = {k: (None if v is None else str(v)) for k, v in g.items()}
print("db rows:", len(got_all), "of", len(pbids), "| error:", "yes" if res.last_error else "no")
json.dump(got_all, open("C:/t/vis-runs/scratch/oq/OQ-18/dbrows.json", "w", encoding="utf-8"), indent=1)
for k in ("9230", "40474", "1099", "57926", "40648"):
    print(k, got_all.get(k))
# does the DB column equal the id the payload row ships?
same = diff = nodb = 0
diffs = []
for r in rows:
    d = got_all.get(r["pb_id"] or "")
    if not d:
        nodb += 1
        continue
    shipped = {v for v in r["chebi"].values() if v}
    dc = "".join(ch for ch in (d.get("chebi_id") or "") if ch.isdigit())
    if dc and dc in shipped:
        same += 1
    else:
        diff += 1
        diffs.append((r["run"], r["name"], r["pb_id"], d.get("chebi_id"), sorted(shipped)))
print("rows whose shipped chebi == DB column of their PathBank id:", same, "| differ:", diff, "| no db row:", nodb)
for x in diffs:
    print("DIFF", x)
# the true ChEBI ids of the two molecules, by name, in the DB (rows with the same name or kegg id)
for q in ("SELECT id, name, chebi_id, kegg_id FROM compounds WHERE kegg_id IN ('C16641','C11173') OR LOWER(name) IN ('irinotecan','sn-38','7-ethyl-10-hydroxycamptothecin')",):
    for g in res._query(q, ()):
        print("NAMEROW", {k: (None if v is None else str(v)) for k, v in g.items()})
res.close()
