"""'name'-level PathBank records that agree only through a PathBank SYNONYM (not the row's own name): list for the eye."""
import json, sys
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _same_compound_name
col = json.load(open(sys.argv[1], encoding="utf-8")); cl = json.load(open(sys.argv[2], encoding="utf-8")); db = json.load(open(sys.argv[3], encoding="utf-8"))
by = {(r["file"], r["i"]): r for r in col}; seen = {}
for it in cl:
    if it["levels"].get("pathbank") != "name": continue
    r = by[(it["file"], it["i"])]; row = db["by_id"][str(r["pathbank_id"])]
    if any(_same_compound_name(o, row["name"]) for o in (r["name"], r["ir_name"]) if o): continue
    seen.setdefault((r["name"], row["name"], r["pathbank_id"]), []).append(it["file"])
for k, v in sorted(seen.items()): print(len(v), "|", k[0], "|", k[2], "|", k[1])
print(len(seen), sum(len(v) for v in seen.values()))
