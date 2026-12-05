import collections
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import libsbml

D = Path("C:/t/vis-runs/scratch/sm-r2/vis41")
NS = "{http://www.sbml.org/sbml/level3/version2/core}"
XH = "{http://www.w3.org/1999/xhtml}"


def species(path):
    root = ET.fromstring(path.read_text(encoding="utf-8"))
    comps = {c.get("id"): c.get("name") for c in root.iter(NS + "compartment")}
    out = {}
    for s in root.iter(NS + "species"):
        note = " ".join("".join(p.itertext()) for p in s.iter(XH + "p") if "Placed in" in "".join(p.itertext()))
        out[s.get("id")] = (s.get("name"), comps[s.get("compartment")], note)
    return out


def warns(path):
    doc = libsbml.readSBMLFromString(path.read_text(encoding="utf-8"))
    doc.checkConsistency()
    return collections.Counter(doc.getError(i).getErrorId() for i in range(doc.getNumErrors()) if doc.getError(i).getSeverity() < 2), \
        sum(1 for i in range(doc.getNumErrors()) if doc.getError(i).getSeverity() >= 2)


for slug in ("artemisinin", "ceramide-sphingolipid", "irinotecan", "sour-taste"):
    b, a = species(D / "base" / (slug + ".sbml")), species(D / "after" / (slug + ".sbml"))
    print("==", slug)
    for k in sorted(set(b) | set(a)):
        if b.get(k) != a.get(k):
            print("  ", k, "| base:", b.get(k, ("-", "-"))[:2], "| after:", a.get(k, ("-", "-"))[:2], "|", (a.get(k) or ("", "", ""))[2][:200])
    wb, eb = warns(D / "base" / (slug + ".sbml"))
    wa, ea = warns(D / "after" / (slug + ".sbml"))
    print("  WARN base", sum(wb.values()), "after", sum(wa.values()), "errors", eb, ea, "delta ids", {k: wa[k] - wb[k] for k in set(wa) | set(wb) if wa[k] != wb[k]})
