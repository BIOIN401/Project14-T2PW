"""Per-row compare of two run_set.py result tables (final43 vs final48)."""
import re, sys
def table(p):
    rows = {}
    for line in open(p, encoding="utf-8"):
        m = re.match(r"\| (\w+) \| [^|]+ \| (\d+)/(\d+) \| [^|]+ \| (\d+) \| (\w+) \|", line)
        if m:
            rows[m[1]] = (int(m[2]), int(m[3]), int(m[4]), m[5] == "yes")
    return rows
a, b = table(sys.argv[1]), table(sys.argv[2])
for k in b:
    fa, ga, ea, pa = a[k]; fb, gb, eb, pb = b[k]
    if (fa, ea, pa) != (fb, eb, pb):
        print(f"{k:14} found {fa}->{fb}/{gb}  extras {ea}->{eb}  pass {pa}->{pb}")
for name, t in (("final43", a), ("final48", b)):
    print(name, "found", sum(v[0] for v in t.values()), "/", sum(v[1] for v in t.values()),
          "extras", sum(v[2] for v in t.values()), "passing", sum(v[3] for v in t.values()))
