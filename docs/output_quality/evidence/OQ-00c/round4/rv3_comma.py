"""Review 3 probe 5: (a) which names make CYP71AV1 answer T4 (ADS); wrong enzyme / absent ADS on the real artemisinin payload; (b) a second cargo on a real transport."""
import copy, importlib.util, json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
from t2pw.vision.checks import output_checks as H
sp = importlib.util.spec_from_file_location("oc_i", "C:/t/vis-runs/scratch/oq/review3-OQ-00c/oc_15316a65.py"); I = importlib.util.module_from_spec(sp); sys.modules["oc_i"] = I; sp.loader.exec_module(I)
runs = dict(l.split("\t")[:2] for l in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#"))
P, R = {}, {}
for slug in ("biotin", "irinotecan", "artemisinin", "urea_cycle"):
    fm = json.loads(Path("C:/t/vis-runs/out/oq/oq00c-d/%s/final_payload.json" % slug).read_text(encoding="utf-8"))
    P[slug] = G._kept(view(build_big_payload(fm), DEFAULT), G.export_options_from_run(runs[slug]))
    R[slug] = json.loads(Path("C:/t/oq/OQ-00c/docs/output_quality/reference/%s.json" % slug).read_text(encoding="utf-8"))
p, r = P["artemisinin"], R["artemisinin"]
from t2pw.vision.drawing_model import from_payload
def drawn(q):
    dm = from_payload(q, "pathway")[0]
    return H._drawn_entities(dm, q)
for e, d in sorted(drawn(p).items()):
    if e.startswith("protein"):
        ks = set(d["names"]) | H._name_variants(d["name"])
        print(e, d["name"], sorted(ks)[:12])
for row in p["entities"]["proteins"]:
    print("row", row["name"], "alias", H._alias_names(row), "carried", H._carried_names(row), "& ADS keys:",
          {x for n in [row["name"]] + H._alias_names(row) + H._carried_names(row) for x in H._name_variants(n)} & H._name_variants("Amorpha-4,11-diene synthase"))
def show(t, q, slug="artemisinin", ids=("T4",)):
    s = H.score(q, R[slug])
    print("\n== " + t, "| enzymes", {k: s["stated"]["enzymes"][k] for k in ("found", "missing", "wrong")}, "| step_fit", s["stated"]["step_fit"]["wrong"], "| wrongly", [(w["reference_step"], w["payload_step"][:4], w["participant"]) for w in s["completion"]["wrongly_added"]])
    for x in s["completion"]["steps"]:
        if x["id"] in ids: print("    ", x["id"], x["status"], x["matches"], x.get("rejected"))
show("as run", p)
q = copy.deepcopy(p); rx = q["processes"]["reactions"]
rx[2]["enzymes"] = copy.deepcopy(rx[3]["enzymes"])
show("#2 FPP -> AD catalysed by CYP71AV1, ADS on no step", q)
q = copy.deepcopy(p); rx = q["processes"]["reactions"]
rx[2]["enzymes"] = copy.deepcopy(rx[5]["enzymes"])
show("control: #2 catalysed by DBR2", q)
for extra in ("ornithine", "putrescine"):
    q = copy.deepcopy(P["urea_cycle"]); t = q["processes"]["transports"][0]
    for e in list(t["elements_with_states"]):
        t["elements_with_states"].append(dict(copy.deepcopy(e), element=extra))
    q["element_locations"]["compound_locations"] += [{"compound": extra, "biological_state": b} for b in (t["from_biological_state"], t["to_biological_state"])]
    dm = from_payload(q, "pathway")[0]
    print("\nmodel moves of transport 0:", [m for x in H._model_steps(dm) if x["kind"] == "transport" and x["idx"] == 0 for m in x["moves"]])
    show("transport #0 + " + extra, q, "urea_cycle", ("U4",))
