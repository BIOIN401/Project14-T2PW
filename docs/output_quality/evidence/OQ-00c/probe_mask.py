"""Reviewer probe (OQ-00c review 1): does the new 'one payload step answers several reference steps' rule hide a wrong addition?
Urea payload of oq00c-a (anchoring on), merged reference. Adds a molecule to reaction #18 (spermidine synthase) and scores."""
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
ref = json.loads(Path("C:/t/oq/OQ-00c/docs/output_quality/reference/urea_cycle.json").read_text(encoding="utf-8"))
exp = G.export_options_from_run(rd)


def kept_of(f):
    return G._kept(view(build_big_payload(f), DEFAULT), exp)


def show(tag, f):
    s = OC.score(kept_of(f), ref)
    wa = [(w["reference_step"], w["payload_step"], w["participant"]) for w in s["completion"]["wrongly_added"]]
    st = {x["id"]: (x["status"], [(m["payload_step"], m["status"], m["added_wrong"]) for m in x["matches"]]) for x in s["completion"]["steps"] if x["id"] in ("A3", "A4", "A5")}
    print("==", tag)
    print("  wrongly_added:", wa)
    print("  tier1 participants wrong:", s["stated"]["participants"]["wrong"])
    for k, v in st.items():
        print("  ", k, v)


rx = fm["processes"]["reactions"]
print("#18:", rx[18]["name"], rx[18]["inputs"], rx[18]["outputs"])
print("#19:", rx[19]["name"], rx[19]["inputs"], rx[19]["outputs"])
show("as run", fm)
for extra in ("spermine", "urea"):
    f = copy.deepcopy(fm)
    f["processes"]["reactions"][18]["outputs"] = list(f["processes"]["reactions"][18]["outputs"]) + [extra]
    show("#18 spermidine synthase + output %r" % extra, f)
