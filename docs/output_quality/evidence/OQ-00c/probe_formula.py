"""probe_formula.py <slug>: for each anchored step, which participants have a formula, and what the completion calls them."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.checks import output_checks as OC  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

slug = sys.argv[1]
rd = dict(line.split("\t")[:2] for line in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#"))[slug]
fm = json.loads(Path("C:/t/vis-runs/out/oq/oq00c-a/%s/final_payload.json" % slug).read_text(encoding="utf-8"))
kept = G._kept(view(build_big_payload(fm), DEFAULT), G.export_options_from_run(rd))
by = {OC._k(r.get("name")): r for r in kept["entities"]["compounds"]}
for i, r in enumerate(kept["processes"]["reactions"]):
    c = r.get("completion")
    if not (isinstance(c, dict) and c.get("source") in ("rhea", "rhea_generic")):
        continue
    nof = [n for n in list(r["inputs"]) + list(r["outputs"]) if OC._formula(by.get(OC._k(n), {})) is None]
    print("#%d %s %s balance=%s inputs=%s outputs=%s no-formula=%s" % (i, r["name"], c["rhea_id"], c.get("balance"), r["inputs"], r["outputs"], nof))
    print("    participants:", [(p["side"], p["name"], p["coefficient"], p.get("payload_name", "<absent>"), p.get("slot")) for p in c["participants"]])
