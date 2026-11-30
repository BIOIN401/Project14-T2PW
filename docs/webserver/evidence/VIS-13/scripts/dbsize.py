import sys
sys.path.insert(0, "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/src")
from t2pw.mapping.map_ids import PathBankDbResolver
db = PathBankDbResolver.from_env()
print(db._query("SELECT COUNT(*) AS n, SUM(LENGTH(synonyms)) AS syn, SUM(LENGTH(name)) AS nm, SUM(synonyms IS NOT NULL AND synonyms<>'') AS nsyn FROM compounds", tuple()))
