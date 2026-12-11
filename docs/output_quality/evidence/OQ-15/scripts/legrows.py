"""usage: legrows.py TREE OUT.json -- compound id rows after pre-freeze, per config, for the four legs whose digest moved."""
import copy
import json
import sys

tree, out = sys.argv[1], sys.argv[2]
sys.path[:0] = [tree + "/tests", tree + "/src"]
import test_compound_resolution_extraction as t  # noqa: E402
from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError, run_prefreeze_resolution  # noqa: E402

LEGS = [
    "runs/2026-07-27_1623/papers/PMC12312563__structures-of-listeria-monocytogenes-mend-in-th/strict/final_mapped.json",
    "runs/2026-07-28_0919/papers/PMC12444477__the-regulation-of-lipid-a-biosynthesis/strict/final_mapped.json",
    "runs_verify/2026-08-22_2147/papers/PMC12096016/research/final_mapped.json",
    "runs_verify/2026-08-25_1216/papers/PMC12856317/strict/final_mapped.json",
]
F = ("db_status", "db_id", "chosen_rule", "pathwhiz_id", "pathbank_compound_id", "chebi_id", "kegg_id", "hmdb_id", "mapped_ids")
res = {}
for leg in LEGS:
    payload = json.loads((t.ROOT / leg).read_text(encoding="utf-8"))
    for name, kw in t._configs():
        staged = copy.deepcopy(payload)
        entry = {}
        try:
            run_prefreeze_resolution(staged, strict_db=kw["strict_db"], db_resolver=kw["db_resolver"], name_index=kw["name_index"])
            entry["rows"] = [{"name": r.get("name"), **{k: r.get(k) for k in F}} for r in staged["entities"]["compounds"]]
        except PrefreezeResolutionError as stop:
            entry["stop"] = stop.code
            entry["detail"] = str(stop)[:600]
        res[leg + "|" + name] = entry
json.dump(res, open(out, "w"), indent=1, sort_keys=True, default=str)
print("ok", len(res))
