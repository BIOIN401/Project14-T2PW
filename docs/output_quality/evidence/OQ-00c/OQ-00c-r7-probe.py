import json, sys
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.vision import diagram, generate as G
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
print("module", OC.__file__)
p = json.load(open("C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/runs_verify/2026-09-06_1425/papers/PMC11405693/research/final_mapped.json", encoding="utf-8"))
kept = G._kept(view(build_big_payload(p), DEFAULT), {}); dm, rep = G._dm(kept, {}); geo = diagram.drawing_geometry(dm); t = X.sbml_text(build_from_payload(kept, {}))
e = [f["where"] + " | " + f["detail"] for f in OC.drawing_vs_sbml(dm, kept, geo, t) if f["severity"] == "error"]
print("errors", len(e))
for x in e:
    print("  ", x[:300])
print("regulation findings", [x for x in e if x.startswith("regulation")])
print("piperonyl findings", [x[:200] for x in e if "iperonyl" in x])
