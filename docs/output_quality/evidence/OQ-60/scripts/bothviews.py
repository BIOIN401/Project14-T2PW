"""bothviews.py <base-label> <head-label>: for the redraw-kit SVGs of the nine showcase pathways x 4 styles: byte identity base vs head, and the node-overlap
count of EACH view (view-core, view-full), counted with the head tree's selfcheck.check_overlaps, on both the base and the head drawing."""
import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, "C:/t/oq/OQ-60/src")
import importlib  # noqa: E402
S = importlib.import_module('t2pw.vision.diagram.selfcheck')

a, b = sys.argv[1:3]
root = Path("C:/t/vis-runs/out/draw")
NS = S.NS


def overlaps(svg):
    r = ET.fromstring(svg)
    out = {}
    for v in r.iter(NS + "g"):
        c = S._cls(v)
        for w in ("view-core", "view-full"):
            if w in c:
                iss = []
                S.check_overlaps(v, w, iss)
                out[w] = sum(int(i.split(": ")[1].split(" ")[0]) for i in iss)
    return out


same = diff = 0
for d in sorted((root / b).iterdir()):
    if not d.is_dir() or d.name == "png":
        continue
    for st in ("auto", "bands", "cell", "spine"):
        fa, fb = root / a / d.name / (st + ".svg"), root / b / d.name / (st + ".svg")
        if not fa.exists() or not fb.exists():
            print(d.name, st, "missing")
            continue
        ta, tb = fa.read_text(encoding="utf-8"), fb.read_text(encoding="utf-8")
        ident = hashlib.sha256(ta.encode()).digest() == hashlib.sha256(tb.encode()).digest()
        same += ident
        diff += not ident
        oa, ob = overlaps(ta), overlaps(tb)
        flag = "" if ident else "  DIFFERENT"
        if oa != ob or any(oa.values()) or any(ob.values()) or not ident:
            print(f"{d.name:22s} {st:6s} overlaps base {oa} head {ob}{flag}")
print("byte-identical", same, "different", diff)
