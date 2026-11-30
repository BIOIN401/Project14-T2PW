"""PathWhiz arms side by side per file: success, error messages (set), created record counts. usage: pwcmp13.py ARM_A ARM_B"""
import json, sys
from pathlib import Path
def load(d):
    out = {}
    for l in (Path(d) / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l); n = Path(r["file"].replace("\\", "/")).stem
        errs = sorted("%s: %s" % (k.rsplit("_", 1)[0], "; ".join(v)) for k, v in (r.get("errors") or {}).items())
        out[n] = (r.get("success"), errs, r.get("created"))
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
for n in sorted(a):
    sa, ea, ca = a[n]; sb, eb, cb = b.get(n, (None, [], None))
    print(n, "success", sa, sb, "| errors", len(ea), len(eb), "same" if ea == eb else "DIFFER", "| created", "same" if ca == cb else "DIFFER")
