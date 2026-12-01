import sys, os, json
sys.path.insert(0, "C:/t/vis22-work/head/src")
from t2pw.mapping import map_ids
from t2pw.mapping.compound_confirm import confirm_candidate, has_database_id
db = map_ids.PathBankDbResolver.from_env()
fn = "S-adenosyl-L-methionine"
rec = {"name": fn}
for lab, f in (("exact", db._map_compound_exact_name), ("syn", db._map_compound_synonym), ("fuzzy", db.map_compound)):
    r = f(fn)
    print(lab, r.get("status"))
    for c in (r.get("candidates") or [])[:10]:
        print("   ", c.get("pathbank_compound_id"), repr(c.get("name")), bool(confirm_candidate(rec, c)), has_database_id(c), c.get("mapped_ids"))
os._exit(0)
