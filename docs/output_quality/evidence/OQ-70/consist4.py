"""OQ-70: t2pw.vision.checks.consistency.cross_format on the four study pathways (replay_r6 payloads), for one tree (OQ70_TREE, default OQ-70).
usage: consist4.py <outfile.json>. Run it for the base tree and for this tree; the difference is what this change does to the cross-format check."""
import json
import os
import sys
from pathlib import Path

tree = os.environ.get("OQ70_TREE", "C:/t/oq/OQ-70")
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.checks import consistency  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict", "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict", "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}
R6 = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r6")
res = {}
for slug, rd in RUNS.items():
    rdir = LEGS / rd
    fm = json.loads((R6 / slug / "payload_after.json").read_text(encoding="utf-8"))
    if os.environ.get("OQ70_ADD_TRANSPORTER"):  # a synthetic transporter on the first transport (the study payloads have none before OQ-20)
        prots = [p["name"] for p in fm["entities"].get("proteins", []) if p.get("name")]
        trs = fm["processes"].get("transports") or []
        if prots and trs:
            trs[0]["transporters"] = [{"entity": prots[0], "entity_type": "protein", "role": "transporter", "provenance": "extracted"}]
            print(slug, "synthetic transporter", prots[0], "on", trs[0].get("name"), flush=True)
    big = build_big_payload(fm)
    export, meta = G.export_options_from_run(str(rdir)), read_run_meta(str(rdir))
    kw = dict(export=export, meta=meta, offline=True, run_dir=str(rdir))
    outs, refused = {}, {}
    for f in ("pwml", "sbml", "sbgn", "kgml"):
        try:
            outs[f] = G.generate(big, DEFAULT, f, **kw)
        except Exception as e:  # GenerateError: a format the exporter refuses for this payload
            refused[f] = " ".join(str(e).split())[:160]
    ir = None
    try:
        ir = G._export_pwml(view(big, DEFAULT), dict(export))[1]
    except Exception as e:
        refused["pwml_ir"] = " ".join(str(e).split())[:160]
    rep = consistency.cross_format(outs, pwml_ir=ir)
    fails = {f["class"]: len(f.get("items", f.get("details", []))) or 1 for f in rep["failures"]}
    res[slug] = {"formats": sorted(outs), "refused": refused, "failure_classes": fails,
                 "failures": [{"class": f["class"], "n": len(f.get("items", f.get("details", []))), "first": str((f.get("items") or f.get("details") or [""])[0])[:240]} for f in rep["failures"]]}
    print(slug, sorted(outs), "refused:", refused, "classes:", fails, flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
