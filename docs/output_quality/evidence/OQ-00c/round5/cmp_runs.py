"""cmp_runs.py <labelA> <labelB>: score.json equal except git_head? checks.json: findings only in A / only in B, per pathway."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
A, B = sys.argv[1], sys.argv[2]
R = Path("C:/t/vis-runs/out/oq")


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "git_head"}
    if isinstance(o, list):
        return [strip(x) for x in o]
    return o


def fk(x):
    return json.dumps(x, sort_keys=True)


for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    sa, sb = (json.loads((R / lab / slug / "score.json").read_text(encoding="utf-8")) for lab in (A, B))
    ca, cb = (json.loads((R / lab / slug / "checks.json").read_text(encoding="utf-8")) for lab in (A, B))
    fa, fb = ({fk(x) for x in c["findings"]} for c in (ca, cb))
    print("## %s: score equal (git_head aside) %s | checks.json bytes equal %s | counts A %s B %s" % (
        slug, strip(sa) == strip(sb), (R / A / slug / "checks.json").read_bytes() == (R / B / slug / "checks.json").read_bytes(),
        {k: v for k, v in ca.get("counts", {}).items()}, {k: v for k, v in cb.get("counts", {}).items()}))
    for tag, s in (("only in A", fa - fb), ("only in B", fb - fa)):
        print("   %s: %d" % (tag, len(s)))
        for x in sorted(s)[:40]:
            d = json.loads(x)
            print("     %s %s | %s | %s" % (d["check"], d["severity"], d["where"], d["detail"][:130]))
