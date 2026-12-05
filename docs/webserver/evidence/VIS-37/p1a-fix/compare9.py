"""compare9.py <base dir> <after dir> <out md>: byte identity per file, and the differing lines of any svg/html that changed."""
import difflib
import hashlib
import sys
from pathlib import Path

base, after, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SL = ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste",
      "furochromone", "ent-item6"]
rows = ["| pathway | format | bytes | sha256 (first 16) | base == after |", "|---|---|---|---|---|"]
diffs = []
same = tot = 0
for s in SL:
    for f in ("pwml", "sbml", "kgml", "sbgn", "svg", "html"):
        a, b = (base / ("%s.%s" % (s, f))).read_bytes(), (after / ("%s.%s" % (s, f))).read_bytes()
        tot += 1
        ok = a == b
        same += ok
        rows.append("| %s | %s | %d | %s | %s |" % (s, f, len(b), hashlib.sha256(b).hexdigest()[:16], "identical" if ok else "DIFFERENT (base %d bytes)" % len(a)))
        if not ok:
            ta, tb = a.decode("utf-8").replace("><", ">\n<").splitlines(), b.decode("utf-8").replace("><", ">\n<").splitlines()
            d = [x for x in difflib.unified_diff(ta, tb, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
            diffs.append("### %s.%s: %d differing lines" % (s, f, len(d)))
            diffs += ["    " + x[:300] for x in d[:12]]
out = ["%d / %d files byte-identical" % (same, tot), ""] + rows + [""] + diffs
outp.write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out[:1] + diffs))
