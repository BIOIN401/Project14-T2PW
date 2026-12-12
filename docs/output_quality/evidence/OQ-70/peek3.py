"""OQ-70 peek: where does N-acetylglutamate appear in the urea SBML (species, reactions, role)? usage: peek3.py <served.sbml> <name-substring>"""
import sys
import xml.etree.ElementTree as ET

core = "{http://www.sbml.org/sbml/level3/version2/core}"
root = ET.parse(sys.argv[1]).getroot()
needle = sys.argv[2].lower()
comp = {c.get("id"): c.get("name") for c in root.iter(core + "compartment")}
sp = {s.get("id"): (s.get("name"), comp[s.get("compartment")]) for s in root.iter(core + "species")}
for sid, (n, c) in sp.items():
    if needle in n.lower():
        print("SPECIES", sid, n, "|", c)
for r in root.iter(core + "reaction"):
    for tag in ("listOfReactants", "listOfProducts", "listOfModifiers"):
        for x in r.iter(core + tag):
            for ref in x:
                n = sp[ref.get("species")]
                if needle in n[0].lower():
                    print(r.get("id"), r.get("name")[:50], tag, ref.get("sboTerm"), n)
