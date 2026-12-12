"""OQ-70 round 3: the merged kit's drawing_vs_sbml on the four study pathways (kit route: output stages, build_big_payload, generate), on one tree.
usage: kit_dvs3.py <tree> <outfile.json> [r6|final_mapped]    (the kit's own score() crashes on the merged reference: OQ-00c item A, so it is not run)"""
import collections
import json
import os
import sys
from pathlib import Path

tree, outfile, src = sys.argv[1], Path(sys.argv[2]), (sys.argv[3] if len(sys.argv) > 3 else "r6")
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.service.final_payload_stages import apply_output_stages  # noqa: E402
from t2pw.vision import diagram  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.checks import output_checks as OC  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict", "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict", "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}
R6 = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r6")
res = {}
for slug, rd in RUNS.items():
    rdir = LEGS / rd
    fm = json.loads((R6 / slug / "payload_after.json").read_text(encoding="utf-8") if src == "r6" else (rdir / "final_mapped.json").read_text(encoding="utf-8"))
    ctx = {"offline": True}
    paper = rdir.parent / "01_source_text.txt"
    if paper.is_file():
        ctx["paper_text"] = paper.read_text(encoding="utf-8", errors="replace")
    apply_output_stages(fm, ctx)
    big = build_big_payload(fm)
    export, meta = G.export_options_from_run(str(rdir)), read_run_meta(str(rdir))
    kw = dict(export=export, meta=meta, offline=True, run_dir=str(rdir))
    sbml = G.generate(big, DEFAULT, "sbml", **kw).decode("utf-8")
    kept = G._kept(view(big, DEFAULT), export)
    dm, rep = G._dm(kept, export)
    out = OC.drawing_vs_sbml(dm, kept, diagram.drawing_geometry(dm), sbml)
    kinds = collections.Counter(" ".join(f["detail"].split()[:3]) for f in out)
    res[slug] = {"n": len(out), "errors": sum(f["severity"] == "error" for f in out), "kinds": dict(kinds), "findings": out}
    print(tree, slug, "findings", len(out), "errors", res[slug]["errors"], dict(kinds.most_common(6)), flush=True)
outfile.write_text(json.dumps(res, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
