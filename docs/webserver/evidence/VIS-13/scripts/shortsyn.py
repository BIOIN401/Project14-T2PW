"""Read-only: how many PathBank compound rows have a short name that is also their own name or one of their synonyms."""
import sys, re, json
sys.path.insert(0, "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/src")
from t2pw.mapping.map_ids import PathBankDbResolver
db = PathBankDbResolver.from_env()
rows = db._query("SELECT id, name, short_name, synonyms FROM compounds WHERE short_name IS NOT NULL AND short_name <> ''", tuple())
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
ok = [int(r["id"]) for r in rows if k(r["short_name"]) and (k(r["short_name"]) == k(r["name"]) or k(r["short_name"]) in {k(x) for x in str(r["synonyms"] or "").split(";")})]
print("rows with short name", len(rows), "short name is own name/synonym", len(ok))
want = [986, 883, 155, 201, 1065, 190, 14804, 629, 6344, 41234, 58034, 15980, 15706, 8387, 41212]
s = set(ok); print({w: (w in s) for w in want})
json.dump(sorted(ok), open(sys.argv[1], "w"))
