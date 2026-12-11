"""usage: replay_diff.py DIR_A DIR_B -> every compound whose id fields or status differ."""
import json
import sys
from pathlib import Path

a, b = Path(sys.argv[1]), Path(sys.argv[2])
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    ra = json.loads((a / slug / "compounds.json").read_text(encoding="utf-8"))
    rb = json.loads((b / slug / "compounds.json").read_text(encoding="utf-8"))
    n = 0
    print(slug, "rows", len(ra["rows"]), len(rb["rows"]), "rebuilt", ra["rebuilt_count"], rb["rebuilt_count"],
          "refused_withheld(B)", len(rb["refused_withheld"]), "(A)", len(ra["refused_withheld"]))
    for x, y in zip(ra["rows"], rb["rows"]):
        if x != y:
            n += 1
            keys = [k for k in x if x[k] != y.get(k)]
            print("  CHANGED #%s %r" % (x["i"], x["name"]))
            for k in keys:
                print("     %s: %r -> %r" % (k, x[k], y.get(k)))
    for w in rb["refused_withheld"]:
        print("  withheld(B):", w)
    print("  changed rows:", n)
