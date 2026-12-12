"""OQ-70: the OQ-00a kit's drawing_vs_sbml on the four study pathways, on this tree's SBML.
usage: kit_dvs.py <outfile.json> <r6|final_mapped>
output_checks.py exists only on branch oq/OQ-00a-check-kit: it is loaded from that worktree by path (nothing is copied into this tree).
Two readings: raw (the kit as it is) and adjusted (SBO:0000284 read as transporter, a modifier that carries t2pw:regulation read as the link it
was written from: the drawing draws that link entity to entity, not on the step). The difference between the two is the kit-side change OQ-00c needs."""
import copy
import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, "C:/t/oq/OQ-70/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
spec = importlib.util.spec_from_file_location("t2pw.vision.checks.output_checks", "C:/t/oq/OQ-00a/src/t2pw/vision/checks/output_checks.py")
OC = importlib.util.module_from_spec(spec)
sys.modules["t2pw.vision.checks.output_checks"] = OC
spec.loader.exec_module(OC)
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.vision import diagram  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

outfile, src = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "r6")
LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict", "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict", "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}
R6 = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r6")
core, t2 = "{http://www.sbml.org/sbml/level3/version2/core}", "{urn:t2pw:clean-model:1}"


def adjust(text: str) -> str:
    root = ET.fromstring(text.encode("utf-8"))
    for lst in root.iter(core + "listOfModifiers"):
        for m in list(lst):
            info = m.find(core + "annotation/" + t2 + "info")
            if info is not None and info.find(t2 + "regulation") is not None:
                lst.remove(m)
            elif m.get("sboTerm") == "SBO:0000284":
                m.set("sboTerm", "SBO:0000013")
    return ET.tostring(root, encoding="unicode")


res = {}
for slug, rd in RUNS.items():
    rdir = LEGS / rd
    fm = json.loads((R6 / slug / "payload_after.json").read_text(encoding="utf-8") if src == "r6" else (rdir / "final_mapped.json").read_text(encoding="utf-8"))
    big = build_big_payload(fm)
    export, meta = G.export_options_from_run(str(rdir)), read_run_meta(str(rdir))
    kw = dict(export=export, meta=meta, offline=True, run_dir=str(rdir))
    sbml = G.generate(big, DEFAULT, "sbml", **kw).decode("utf-8")
    kept = G._kept(view(big, DEFAULT), export)
    dm, rep = G._dm(kept, export)
    geometry = diagram.drawing_geometry(dm)
    raw = OC.drawing_vs_sbml(dm, kept, geometry, sbml)
    adj = OC.drawing_vs_sbml(dm, kept, geometry, adjust(sbml))
    res[slug] = {"raw": raw, "adjusted": adj}
    print(slug, "raw findings:", len(raw), "adjusted:", len(adj), flush=True)
    for f in adj[:12]:
        print("   ADJ", f["severity"], f["where"][:60], "|", f["detail"][:200], flush=True)
    for f in raw[:6]:
        print("   RAW", f["severity"], f["where"][:60], "|", f["detail"][:200], flush=True)
outfile.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
