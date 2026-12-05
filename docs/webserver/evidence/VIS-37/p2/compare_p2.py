"""compare_p2.py <p1b after9> <p2 after9> <out md>: byte identity of pwml, kgml, sbgn, svg, html per pathway; the sbml differs by the layout only
(strip-equality is checked in p2_proof.py). All printing is ASCII-safe."""
import hashlib
import sys
from pathlib import Path

base, after, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SL = ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste", "furochromone", "ent-item6"]
rows = ["| pathway | format | bytes | sha256 (first 16) | phase 1b == phase 2 |", "|---|---|---|---|---|"]
same = tot = 0
for s in SL:
    for f in ("pwml", "kgml", "sbgn", "svg", "html"):
        a, b = (base / ("%s.%s" % (s, f))).read_bytes(), (after / ("%s.%s" % (s, f))).read_bytes()
        tot += 1
        same += a == b
        rows.append("| %s | %s | %d | %s | %s |" % (s, f, len(b), hashlib.sha256(b).hexdigest()[:16], "identical" if a == b else "DIFFERENT (1b %d bytes)" % len(a)))
out = ["%d / %d files byte-identical (pwml, kgml, sbgn, svg, html)" % (same, tot), ""] + rows
outp.write_text("\n".join(out) + "\n", encoding="utf-8")
print(out[0])
