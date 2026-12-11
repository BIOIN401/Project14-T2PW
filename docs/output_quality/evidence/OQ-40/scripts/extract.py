"""Copy the committed evidence out of the replay dir: per pathway the stage report and, per reaction, before/after inputs and outputs + completion."""
import json
import shutil
from pathlib import Path

base = Path("C:/t/vis-runs/scratch/oq/OQ-40/replay")
out = Path("C:/t/oq/OQ-40/docs/output_quality/evidence/OQ-40/replay")
out.mkdir(parents=True, exist_ok=True)
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    a = json.loads((base / slug / "payload_after.json").read_text(encoding="utf-8"))
    b = json.loads((base / slug / "payload_before.json").read_text(encoding="utf-8"))
    rows = []
    for rb, ra in zip(b["processes"]["reactions"], a["processes"]["reactions"]):
        rows.append({"name": ra.get("name"), "biological_state": ra.get("biological_state"), "enzymes": [e.get("entity") for e in ra.get("enzymes") or []],
                     "paper_inputs": rb.get("inputs"), "paper_outputs": rb.get("outputs"), "inputs_after": ra.get("inputs"), "outputs_after": ra.get("outputs"),
                     "evidence": rb.get("evidence"), "completion": ra.get("completion")})
    (out / f"{slug}_reactions.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copy(base / slug / "report.json", out / f"{slug}_stage_report.json")
    new = [c for c in a["entities"]["compounds"] if c.get("db_added")]
    (out / f"{slug}_new_compound_rows.json").write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
scr = Path("C:/t/oq/OQ-40/docs/output_quality/evidence/OQ-40/scripts")
scr.mkdir(exist_ok=True)
for n in ("replay.py", "replay1.sh", "hitrate.py", "report_md.py", "render_check.py", "mkdata.py", "show.py", "extract.py"):
    shutil.copy(Path("C:/t/vis-runs/scratch/oq/OQ-40") / n, scr / n)
print("ok")
