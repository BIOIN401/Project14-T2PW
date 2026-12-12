"""probe_score.py <slug> [<payload label dir>]: OC.score on the final_payload.json of an oq run against the merged reference of this tree."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.vision.checks import output_checks as OC  # noqa: E402

slug = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else "oq-base16"
ref = OC.load_reference("C:/t/oq/OQ-00c", slug)
pay = json.loads(Path("C:/t/vis-runs/out/oq/%s/%s/final_payload.json" % (label, slug)).read_text(encoding="utf-8"))
sc = OC.score(pay, ref)
print(slug, "totals", json.dumps(sc["totals"]))
print("  counts", json.dumps(sc["completion"]["counts"]))
print("  refprobs", [(p["step"], p["field"], p["name"][:40], p["problem"][:30]) for p in sc["reference_problems"]])
print("  not_scored", sc["reference_not_scored"])
print("  wrongly", [(w["reference_step"], w["participant"]) for w in sc["completion"]["wrongly_added"]])
for k, v in sc["stated"].items():
    print("  t1", k, v["found"], "/", v["total"], "missing", v["missing"][:8], "wrong", v["wrong"][:8], v.get("effect_wrong", ""))
for st in sc["completion"]["steps"]:
    print("  step", st["id"], st["status"], [(m["payload_step"][:40], m["status"], m["added_wrong"]) for m in st["matches"]], ("REJ " + str(st["rejected"])[:300]) if st.get("rejected") else "")
