"""Fuzzy scores of map_compound for a few (query, row) pairs (fake _query, no DB)."""
import sys
from unittest.mock import patch
sys.path.insert(0, "C:/t/vis18/src")
from t2pw.mapping.map_ids import PathBankDbResolver
r = PathBankDbResolver.__new__(PathBankDbResolver)
r.last_error = ""
def row(cid, name, syn=""):
    return {"id": cid, "name": name, "short_name": "", "hmdb_id": "", "kegg_id": "C00001", "chebi_id": "", "pubchem_cid": "",
            "cas": "", "biocyc_id": "", "chemspider_id": "", "drugbank_id": "", "synonyms": syn}
for q, n in [("gluconate", "6-phosphogluconate"), ("glutamate", "glutamate 5-semialdehyde"), ("serine", "O-acetyl-L-serine"), ("acetyl CoA", "acetoacetyl CoA"), ("coenzyme A", "coenzyme A disulfide"), ("glucose phosphate", "glucose phosphate ester"), ("lipid A", "lipid A disaccharide"),
             ("hydroxybutyrate", "3-hydroxybutyrate"), ("D-glucose 6-phosphate", "glucose 6-phosphate"),
             ("glycerol 3-phosphate", "glycerol 3-phosphate cytidylyltransferase")]:
    with patch.object(r, "_query", return_value=[row(7, n)]):
        res = r.map_compound(q)
    print(repr(q), repr(n), res["status"], res["candidates"][0]["score"])
