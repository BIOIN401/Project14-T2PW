import sys
import xml.etree.ElementTree as ET
from pathlib import Path

D = Path("C:/t/vis-runs/scratch/sm-r2/vis41")
NS = "{http://www.sbml.org/sbml/level3/version2/core}"
for slug, ent in (("ceramide-sphingolipid", "ceramide"), ("irinotecan", "irinotecan (CPT-11)")):
    root = ET.fromstring((D / "after" / (slug + ".sbml")).read_text(encoding="utf-8"))
    comps = {c.get("id"): c.get("name") for c in root.iter(NS + "compartment")}
    sp = {s.get("id"): (s.get("name"), comps[s.get("compartment")]) for s in root.iter(NS + "species")}
    print("==", slug)
    for r in root.iter(NS + "reaction"):
        refs = [x.get("species") for x in r.iter() if x.get("species")]
        hit = [(sp[i][1]) for i in refs if sp[i][0] == ent]
        if hit:
            print("  ", r.get("id"), (r.get("name") or "")[:50], hit)
    print("  species", [(k, v[1]) for k, v in sp.items() if v[0] == ent])
