"""Review round 1 checks: the constant equals the eye review's wrong set; rows sharing 1987's short name; 1987's lists."""
import json, re, sys
sys.path.insert(0, "C:/t/vis16/src")
from t2pw.mapping.refresh_short_names import WRONG_SHORT_NAME
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
V = json.load(open("C:/t/vis16-work/verdicts.json", encoding="utf-8"))
wrong = {int(i) for i, v in V.items() if v["verdict"] == "wrong"}
print("constant == review wrong set:", set(WRONG_SHORT_NAME) == wrong, len(wrong))
D = json.load(open("C:/t/vis16/data/pathbank_short_names.json", encoding="utf-8"))
print("data == constant:", D["wrong_short_name"] == sorted(WRONG_SHORT_NAME))
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
key = k([r for r in rows if r["id"] == "1987"][0]["short_name"])
print("rows with 1987's short-name key:", [(r["id"], ascii(r["name"][:40])) for r in rows if k(r["short_name"]) == key])
print("1987 in:", [n for n in ("not_synonym", "owned", "shared", "curated") if 1987 in D[n]])
