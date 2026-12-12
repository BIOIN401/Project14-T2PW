"""coenzyme-a: is the ECF complex drawn as a protein? Same call as the kit (export options of the run). usage: r3_cx3.py <tree>"""
import sys, json
import xml.etree.ElementTree as ET
tree = sys.argv[1]
sys.path.insert(0, tree + "/src")
from t2pw.vision import diagram, generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import view, DEFAULT
fm = json.load(open("C:/t/vis-runs/out/oq/OQ50m3-nine/coenzyme-a/final_payload.json", encoding="utf-8"))
export = G.export_options_from_run("C:/t/vis-runs/scratch/oq/OQ-50/nine/coenzyme-a")
kept = G._kept(view(build_big_payload(fm), DEFAULT), export)
dm, rep = G._dm(kept, export)
print("single:", [(e["key"], e["name"]) for e in dm["entities"]["protein_complexes"] if e.get("single_protein")])
chosen, svg, m, lay = diagram._draw(dm, "spine")
NS = "{http://www.w3.org/2000/svg}"
for g in ET.fromstring(svg).iter(NS + "g"):
    if g.get("data-ent") == "protein_complex:pc_1":
        print(g.get("class"), g.get("data-comp"))
print(diagram.selfcheck(dm, svg)["failures"][:3])
