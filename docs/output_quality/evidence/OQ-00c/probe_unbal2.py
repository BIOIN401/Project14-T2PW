"""probe_unbal2.py: the urea CPS1 step (#7, RHEA:18029, 2 ATP / 2 ADP / 2 H+) of the oq00c-a payload with formulas injected: balanced with the record's coefficients?"""
import copy
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.checks import output_checks as OC  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

rd = dict(line.split("\t")[:2] for line in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#"))["urea_cycle"]
fm = json.loads(Path("C:/t/vis-runs/out/oq/oq00c-a/urea_cycle/final_payload.json").read_text(encoding="utf-8"))
kept = G._kept(view(build_big_payload(fm), DEFAULT), G.export_options_from_run(rd))
F = {"ammonia": "H4N", "Hydrogen carbonate": "CHO3", "Adenosine triphosphate": "C10H12N5O13P3", "carbamoyl phosphate": "CH2NO5P",
     "Adenosine diphosphate": "C10H12N5O10P2", "Pi": "HO4P", "H+": "H"}
for c in kept["entities"]["compounds"]:
    if c["name"] in F:
        c["formula"] = F[c["name"]]


def unb(k):
    return [(f["severity"], f["where"], f["detail"][:400]) for f in OC.invariants(k) if f["check"] == "invariants:unbalanced_step" and "#7 " in f["where"]]


print("as run, formulas injected:", unb(kept))
k2 = copy.deepcopy(kept)
for p in k2["processes"]["reactions"][7]["completion"]["participants"]:
    if p["name"] == "ATP":
        p["coefficient"] = 1
print("ATP coefficient 2 -> 1:", unb(k2))
k3 = copy.deepcopy(kept)
k3["processes"]["reactions"][7]["completion"]["source"] = "none"
print("same step, not anchored (all counted as 1):", unb(k3))
print("names:", [(p["side"], p["name"], p["coefficient"], OC._participant_name(kept, {"idx": 7}, p)) for p in kept["processes"]["reactions"][7]["completion"]["participants"]])
print("rx 7:", kept["processes"]["reactions"][7]["inputs"], kept["processes"]["reactions"][7]["outputs"])
print([(c["name"], c.get("formula")) for c in kept["entities"]["compounds"] if c["name"] in F])
print("rows k=ammonia:", [(c["name"], c.get("formula"), (c.get("enrichment") or {}).get("compound", {}).get("formula")) for c in kept["entities"]["compounds"] if OC._k(c["name"]) == "ammonia"])
dm = OC.__dict__["_ent"]
