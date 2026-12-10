"""Copy the round-2 evidence out of rr/ into docs/output_quality/evidence/OQ-40/replay_r4 (reports, reactions, new rows, changes, views, render check, scripts)."""
import json
import shutil
from pathlib import Path

RR = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")
LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict", "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict", "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}
EV = Path("C:/t/oq/OQ-40/docs/output_quality/evidence/OQ-40")
out = EV / "replay_r4"
out.mkdir(parents=True, exist_ok=True)
for slug, rel in RUNS.items():
    a = json.loads((RR / "replay_r4" / slug / "payload_after.json").read_text(encoding="utf-8"))
    b = json.loads((LEGS / rel / "final_mapped.json").read_text(encoding="utf-8"))
    rows = []
    for rb, ra in zip(b["processes"]["reactions"], a["processes"]["reactions"]):
        rows.append({"name": ra.get("name"), "biological_state": ra.get("biological_state"), "enzymes": [e.get("entity") for e in ra.get("enzymes") or []],
                     "paper_inputs": rb.get("inputs"), "paper_outputs": rb.get("outputs"), "inputs_after": ra.get("inputs"), "outputs_after": ra.get("outputs"),
                     "evidence": rb.get("evidence"), "evidence_checks": [c.get("check") for c in rb.get("evidence_checks") or []],
                     "provenance_lineage_origins_after": [e.get("origin") for e in ra.get("provenance_lineage") or []], "completion": ra.get("completion")})
    (out / f"{slug}_reactions.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copy(RR / "replay_r4" / slug / "report.json", out / f"{slug}_stage_report.json")
    new = [c for c in a["entities"]["compounds"] if c.get("db_added")]
    (out / f"{slug}_new_compound_rows.json").write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
shutil.copy(RR / "changes_r4.json", out / "changes_vs_round1.json")
shutil.copy(RR / "view_check.json", out / "view_check.json")
shutil.copy(RR / "render_check_r4.json", out / "render_check_r4.json")
shutil.copy(RR / "report_r4.md", EV / "added_participants_and_outcomes.md")
scr = EV / "scripts"
for n in ("replay2.py", "replay2.sh", "report_md2.py", "view_check.py", "render_check2.py", "post.sh", "limitprobe.py", "limitprobe.sh", "extract2.py", "counts.py"):
    shutil.copy(RR / n, scr / n)
lp = Path("C:/t/vis-runs/logs/oq/oq40-lp.log").read_text(encoding="utf-8", errors="replace").splitlines()
(out / "rhea_limit_probe.txt").write_text("\n".join(l for l in lp if l.startswith(("no_limit", "limit_20000", "EXIT"))) + "\n", encoding="utf-8")
print("ok")
