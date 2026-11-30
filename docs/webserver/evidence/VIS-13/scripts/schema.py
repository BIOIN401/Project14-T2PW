"""Read-only: PathBank tables / columns relevant to 'compounds used by curated pathways'."""
import sys
sys.path.insert(0, "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/src")
from t2pw.mapping.map_ids import PathBankDbResolver
db = PathBankDbResolver.from_env()
t = [list(r.values())[0] for r in db._query("SHOW TABLES", tuple())]
print(len(t), [x for x in t if any(k in x for k in ("pathway", "compound", "element", "reaction", "visual"))])
for name in ("pathways", "compound_locations", "super_pathway_visualizations", "reaction_left_elements"):
    if name in t:
        print(name, [r.get("Field") for r in db._query("SHOW COLUMNS FROM " + name, tuple())])
