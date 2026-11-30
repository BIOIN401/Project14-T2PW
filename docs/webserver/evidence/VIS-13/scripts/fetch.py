"""Read-only SELECTs (repo helper, .env of the main checkout, never printed): every compounds row's names / ids, and
the compound ids drawn in PathBank's curated pathways (super_pathway_visualizations.rank <= 3)."""
import json, sys
sys.path.insert(0, "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/src")
from t2pw.mapping.map_ids import PathBankDbResolver
db = PathBankDbResolver.from_env()
def q(sql):
    r = db._query(sql, tuple())
    if getattr(db, "last_error", ""):
        print("QUERY_ERROR", str(db.last_error).split(":", 1)[0]); sys.exit(3)
    return r
print("pv cols", [r.get("Field") for r in q("SHOW COLUMNS FROM pathway_visualizations")])
rows = q("SELECT id, name, short_name, synonyms, hmdb_id, kegg_id, chebi_id, pubchem_cid, moldb_inchikey FROM compounds")
rows = [{k: (None if v is None else str(v)) for k, v in r.items()} for r in rows]
print("compounds", len(rows))
ranks = q("SELECT rank, COUNT(*) AS n FROM super_pathway_visualizations GROUP BY rank")
print("ranks", [(str(r["rank"]), int(r["n"])) for r in ranks])
json.dump(rows, open(sys.argv[1], "w", encoding="utf-8"))
