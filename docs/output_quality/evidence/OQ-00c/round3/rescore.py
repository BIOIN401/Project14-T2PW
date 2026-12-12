import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.vision import generate as G
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
rows = dict(l.split("\t")[:2] for l in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#"))
for slug, rd in rows.items():
    d = Path("C:/t/vis-runs/out/oq/oq00c-d/" + slug)
    fm = json.loads((d / "final_payload.json").read_text(encoding="utf-8"))
    ref = json.loads(Path("C:/t/oq/OQ-00c/docs/output_quality/reference/%s.json" % slug).read_text(encoding="utf-8"))
    k = G._kept(view(build_big_payload(fm), DEFAULT), G.export_options_from_run(rd))
    new = OC.score(k, ref)
    saved = json.loads((d / "score.json").read_text(encoding="utf-8"))
    sv = saved.get("score", saved)
    print(slug, "NEW", new["totals"])
    print(slug, "OLD", sv["totals"])
    print("   completion identical:", json.dumps(new["completion"], sort_keys=True) == json.dumps(sv["completion"], sort_keys=True),
          "| stated identical:", json.dumps(new["stated"], sort_keys=True) == json.dumps(sv["stated"], sort_keys=True))
    print("   wrongly_added new:", [(w["reference_step"], w["payload_step"], w["participant"]) for w in new["completion"]["wrongly_added"]])
    print("   wrongly_added old:", [(w["reference_step"], w["payload_step"], w["participant"]) for w in sv["completion"]["wrongly_added"]])
