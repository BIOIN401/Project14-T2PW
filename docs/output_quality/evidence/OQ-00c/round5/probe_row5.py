"""Row 5 reproduction: for each study pathway, the saved final_payload.json of a kit run (arg1 = run label) through the kit's own payload -> kept path,
then the lost rows of model_vs_drawing step 1 with what the payload row is and what kept holds under that name. Run with PYTHONPATH=<tree>/src."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[2] + "/src")  # python -I drops PYTHONPATH
from t2pw.vision import generate as G
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view

label = sys.argv[1]
runs = dict(ln.split("\t")[:2] for ln in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#"))


def mname(m):
    return m.get("name") if isinstance(m, dict) else m


for slug, rd in runs.items():
    fm = json.loads(Path("C:/t/vis-runs/out/oq/%s/%s/final_payload.json" % (label, slug)).read_text(encoding="utf-8"))
    kept = G._kept(view(build_big_payload(fm), DEFAULT), G.export_options_from_run(rd))
    labels = OC._model_sigs(fm)
    lost = sorted(set(labels) - set(OC._model_sigs(kept)), key=str)
    print("\n#### %s: %d lost rows (step 1 of model_vs_drawing)" % (slug, len(lost)))
    cx = {OC._k(c.get("name")): c for c in (fm.get("entities") or {}).get("protein_complexes") or [] if isinstance(c, dict)}
    kp = {OC._k(c.get("name")) for c in (kept.get("entities") or {}).get("proteins") or [] if isinstance(c, dict)}
    for sig, i in lost:
        c = cx.get(sig[1]) if sig[0] == "protein_complex" else None
        info = ""
        if c:
            comps = [mname(m) for m in c.get("components") or []]
            info = "generation_reason=%s components=%s protein in kept: %s" % (c.get("generation_reason"), comps, [k for k in map(OC._k, comps) if k in kp])
        print("  %-60s | %s" % (labels[(sig, i)], info))
