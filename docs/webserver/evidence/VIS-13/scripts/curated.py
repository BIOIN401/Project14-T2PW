"""Read-only: compound ids drawn (compound_locations) in pathways whose super pathway visualization has rank <= 3."""
import json, sys
sys.path.insert(0, "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/src")
from t2pw.mapping.map_ids import PathBankDbResolver
db = PathBankDbResolver.from_env()
def q(sql):
    r = db._query(sql, tuple())
    if getattr(db, "last_error", ""):
        print("QUERY_ERROR", str(db.last_error).split(":", 1)[0]); sys.exit(3)
    return r
a = q("SELECT DISTINCT cl.compound_id AS c FROM compound_locations cl JOIN pathway_visualizations pv ON pv.id = cl.pathway_visualization_id "
      "JOIN pathways p ON p.id = pv.pathway_id JOIN super_pathway_visualizations s ON s.id = p.primary_spv WHERE s.rank <= 3")
b = q("SELECT DISTINCT cl.compound_id AS c FROM compound_locations cl JOIN pathway_visualizations pv ON pv.id = cl.pathway_visualization_id "
      "JOIN super_pathway_visualizations s ON s.named_for_type = 'Pathway' AND s.named_for_id = pv.pathway_id WHERE s.rank <= 3")
A, B = {int(r["c"]) for r in a}, {int(r["c"]) for r in b}
print("primary_spv route", len(A), "named_for route", len(B), "union", len(A | B))
json.dump(sorted(A | B), open(sys.argv[1], "w"))
