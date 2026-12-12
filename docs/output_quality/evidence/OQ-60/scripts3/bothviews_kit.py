"""bothviews_kit.py <labelA> <labelB>: kit SVGs (out/oq/<label>/<slug>/<style>.svg): node overlaps of EACH view (head selfcheck.check_overlaps) per drawing."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, "C:/t/oq/OQ-60/src")
import importlib  # noqa: E402

S = importlib.import_module("t2pw.vision.diagram.selfcheck")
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


for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    for st in ("auto", "bands", "cell", "spine"):
        row = []
        for lab in sys.argv[1:3]:
            f = Path(f"C:/t/vis-runs/out/oq/{lab}/{slug}/{st}.svg")
            row.append(overlaps(f.read_text(encoding="utf-8")) if f.exists() else "missing")
        print(slug, st, "|", sys.argv[1], row[0], "|", sys.argv[2], row[1])
