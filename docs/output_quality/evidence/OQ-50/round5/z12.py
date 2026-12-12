"""z12.py TREE LABEL slug... : the transporter_places check on the kit outputs of LABEL (payload = final_payload.json, SBML = served.sbml)."""
import json, sys
tree, lab = sys.argv[1:3]
sys.path.insert(0, tree + "/src")
from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
from t2pw.vision.checks import output_checks as O
for slug in sys.argv[3:]:
    d = "C:/t/vis-runs/out/oq/%s/%s/" % (lab, slug)
    fm = json.load(open(d + "final_payload.json", encoding="utf-8"))
    kept = G._kept(view(build_big_payload(fm), DEFAULT), {})
    f = O.transporter_places(kept, open(d + "served.sbml", encoding="utf-8").read())
    print(slug, len(f))
    for x in f: print("   ", x["where"], "|", x["detail"])
