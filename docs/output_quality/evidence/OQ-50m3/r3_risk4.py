import sys
import xml.etree.ElementTree as ET
sys.path.insert(0, sys.argv[1] + "/src"); sys.path.insert(0, sys.argv[1] + "/tests")
from t2pw.vision import diagram
from t2pw.vision.drawing_model import from_payload
import test_oq_70_sbml_completeness as A
import test_oq_70b_agree as B
NS = "{http://www.w3.org/2000/svg}"
SB = A.SB

def drawn(p, name):
    dm, rep = from_payload(p, "x")
    root = ET.fromstring(diagram.render_svg(dm))
    out = []
    for g in root.iter(NS + "g"):
        if g.get("data-ent") and name == next((t.text for t in g if t.tag == NS + "title"), "").split("\n")[0].split(" [")[0]:
            out.append(g.get("data-comp"))
    return out

def sbml_places(root, name):
    comps = {c.get("id"): c.get("name") for c in root.iter(SB + "compartment")}
    return [comps[s.get("compartment")] for s in root.iter(SB + "species") if s.get("name") == name]

p = A.reg_payload(); p["element_locations"] = {"protein_locations": [{"protein": "Act1", "biological_state": "peri"}]}
print("70 Act1   drawing", drawn(p, "Act1"), "sbml", sbml_places(A.doc(p), "Act1"))
p = B.payload()
p["processes"]["reactions"] = [B.rx("r1", ["A"], ["B"], [B.enz("EnzX")])]
p["processes"]["interactions"] = [B.link("Drug", "EnzX"), B.link("Drug two", "EnzX", biological_state="peri")]
p["element_locations"] = {"compound_locations": [{"compound": "Drug", "biological_state": "peri"}]}
print("70b Drug  drawing", drawn(p, "Drug"), "sbml", sbml_places(B.doc(p), "Drug"), "| Drug two drawing", drawn(p, "Drug two"), "sbml", sbml_places(B.doc(p), "Drug two"))
p = B.world([B.rx("r1", ["A"], ["B"], [B.enz("EnzX", prov="inferred")])], [B.link("Drug", "EnzX")])
print("s5 Drug   drawing", drawn(p, "Drug"), "sbml", sbml_places(B.doc(p), "Drug"))
