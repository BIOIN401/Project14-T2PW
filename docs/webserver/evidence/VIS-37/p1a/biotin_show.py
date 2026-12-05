"""biotin_show.py <tree src> <outdir>: a "show dir" the drawing kit can read, for the biotin run (PWML refused, payload draws).
pwml_ir.json = the drawing model from the kept payload (drawkit_v34.py hands that JSON to render._draw);
final_payload.json = the run's final_mapped.json, checked: build_big_payload(it) == big_from_run(rd);
replay.json = {"slug": "biotin", "run_dir": rd}."""
import json
import sys
from pathlib import Path

src, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, src)
from t2pw.service.final_payload import effective_pathway_name  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.drawing_model import from_payload  # noqa: E402
from t2pw.vision.payload import big_from_run, build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

RD = "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict"
out.mkdir(parents=True, exist_ok=True)
fm = json.load(open(Path(RD) / "final_mapped.json", encoding="utf-8"))
(out / "final_payload.json").write_text(json.dumps(fm, ensure_ascii=False, indent=1), encoding="utf-8")
same = build_big_payload(json.load(open(out / "final_payload.json", encoding="utf-8"))) == big_from_run(RD)
(out / "replay.json").write_text(json.dumps({"slug": "biotin", "run_dir": RD}), encoding="utf-8")
big = big_from_run(RD)
kept = G._kept(view(big, DEFAULT), G.export_options_from_run(RD))
dm, rep = from_payload(kept, effective_pathway_name(kept, "Generated Pathway"))
(out / "pwml_ir.json").write_text(json.dumps(dm, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "drawing_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"build_big_payload(final_payload.json) == big_from_run(rd)": same, "folds": [f["name"] for f in rep["merged_named_rows"]]}))
