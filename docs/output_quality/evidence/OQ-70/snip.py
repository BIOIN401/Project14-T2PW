"""OQ-70: print one reaction, one db-added species and one regulator link of the urea SBML (after), as a sample for the RESULT. usage: snip.py <served.sbml> <outfile>"""
import sys
import xml.etree.ElementTree as ET

core = "{http://www.sbml.org/sbml/level3/version2/core}"
t2 = "{urn:t2pw:clean-model:1}"
root = ET.parse(sys.argv[1]).getroot()
out = []
for r in root.iter(core + "reaction"):
    if r.get("id") == "r_2":
        el = ET.fromstring(ET.tostring(r))
        for n in list(el):
            if n.tag == core + "notes":
                el.remove(n)
        out.append(ET.tostring(el, encoding="unicode"))
for s in root.iter(core + "species"):
    if s.find(core + "annotation/" + t2 + "info/" + t2 + "dbAdded") is not None:
        el = ET.fromstring(ET.tostring(s))
        for n in list(el):
            if n.tag == core + "notes":
                el.remove(n)
        out.append(ET.tostring(el, encoding="unicode"))
        break
for i in root.iter(t2 + "interaction"):
    out.append(ET.tostring(i, encoding="unicode"))
open(sys.argv[2], "w", encoding="utf-8").write("\n\n".join(x.replace(' xmlns:ns0="urn:t2pw:clean-model:1"', "") for x in out))
