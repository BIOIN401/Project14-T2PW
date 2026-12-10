"""usage: sweep.py TREE OUT.json -- the golden-digest sweep of test_compound_resolution_extraction on one tree."""
import json
import sys

tree, out = sys.argv[1], sys.argv[2]
sys.path[:0] = [tree + "/tests", tree + "/src"]
import test_compound_resolution_extraction as t  # noqa: E402

res = {}
for leg, expected in t.GOLDEN.items():
    payload = json.loads((t.ROOT / leg).read_text(encoding="utf-8"))
    actual, stops = t._leg_digest(payload)
    res[leg] = {"golden": expected, "actual": actual, "stops": stops, "expected_stops": t._expected_outcomes(leg)}
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
print("legs", len(res), "src", t.cr.__file__)
