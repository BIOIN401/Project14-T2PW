"""Paper label and paper-only view of the study runs: before the stage (final_mapped.json) and after (replay_r4 payload_after.json)."""
import json
import os
import sys
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-40/src")
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision.payload import build_big_payload, row_provenance  # noqa: E402
from t2pw.vision.view import PAPER_ONLY, view  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
NEW = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r4")
res = {}
for slug, rel in RUNS.items():
    before = json.loads((LEGS / rel / "final_mapped.json").read_text(encoding="utf-8"))
    after = json.loads((NEW / slug / "payload_after.json").read_text(encoding="utf-8"))
    nb = [r["name"] for r in view(build_big_payload(before), PAPER_ONLY)["processes"]["reactions"]]
    na = [r["name"] for r in view(build_big_payload(after), PAPER_ONLY)["processes"]["reactions"]]
    lost = list(nb)
    for n in na:
        if n in lost:
            lost.remove(n)
    kinds = []
    for rb, ra in zip(before["processes"]["reactions"], after["processes"]["reactions"]):
        if (ra.get("completion") or {}).get("source") in ("rhea", "rhea_generic"):
            kb = [r["kind"] for r in row_provenance(rb, {}, "paper")]
            ka = [r["kind"] for r in row_provenance(ra, {}, "paper")]
            kinds.append({"reaction": ra["name"], "before": kb, "after": ka, "paper_kept": "paper" in ka or "paper" not in kb})
    res[slug] = {"paper_only_reactions_before": len(nb), "after": len(na), "lost": lost, "anchored": len(kinds), "paper_label_lost": [k for k in kinds if not k["paper_kept"]],
                 "kinds": kinds}
    print(slug, len(nb), len(na), "lost", lost, "anchored", len(kinds), "label lost", len(res[slug]["paper_label_lost"]))
Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/view_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
