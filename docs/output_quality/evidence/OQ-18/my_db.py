"""OQ-18 implementer's own SELECT-only check of the three PathBank rows (id, name, chebi_id, kegg_id)."""
import sys
sys.path.insert(0, "C:/t/oq/OQ-18/src")
from dotenv import load_dotenv
load_dotenv("C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env", override=False)
from t2pw.mapping.map_ids import PathBankDbResolver

res = PathBankDbResolver.from_env()
print("configured:", res is not None)
for g in res._query("SELECT id, name, kegg_id, chebi_id FROM compounds WHERE id IN (%s,%s,%s)", (9230, 40474, 1099)):
    print({k: (None if v is None else str(v)) for k, v in g.items()})
res.close()
