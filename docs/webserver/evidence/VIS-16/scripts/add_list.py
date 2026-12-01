"""Add wrong_short_name (refresh_short_names.WRONG_SHORT_NAME, sorted) to data/pathbank_short_names.json, in the same
place and format refresh() writes it; the DB-derived lists are untouched (no DB call)."""
import json, sys
sys.path.insert(0, "C:/t/vis16/src")
from t2pw.mapping.refresh_short_names import WRONG_SHORT_NAME
p = "C:/t/vis16/data/pathbank_short_names.json"
data = json.loads(open(p, encoding="utf-8").read())
before = {k: len(v) for k, v in data.items() if isinstance(v, list)}
data.pop("wrong_short_name", None)
data["wrong_short_name"] = sorted(WRONG_SHORT_NAME)
open(p, "w", encoding="utf-8", newline="\n").write(json.dumps(data, separators=(",", ":")) + "\n")
print(before, "->", {k: len(v) for k, v in data.items() if isinstance(v, list)})
