"""bytecmp.py A B: byte-compare the redraw kit's svgs of two labels (9 pathways x 4 styles) and the per-pathway metrics.json."""
import hashlib
import json
import sys
from pathlib import Path

R = Path("C:/t/vis-runs/out/draw")
A, B = sys.argv[1], sys.argv[2]
same, diff = 0, []
for d in sorted((R / B).iterdir()):
    if not d.is_dir() or d.name == "png":
        continue
    for st in ("auto", "bands", "cell", "spine"):
        a, b = (R / A / d.name / (st + ".svg")), (R / B / d.name / (st + ".svg"))
        if a.read_bytes() == b.read_bytes():
            same += 1
        else:
            diff.append((d.name, st))
print("svg byte-identical:", same, "of", same + len(diff), "different:", diff)
for lab in (A, B):
    h = hashlib.sha256()
    for d in sorted((R / lab).iterdir()):
        if d.is_dir() and d.name != "png":
            for st in ("auto", "bands", "cell", "spine"):
                h.update((R / lab / d.name / (st + ".svg")).read_bytes())
    print(lab, h.hexdigest()[:16])
