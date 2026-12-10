"""OQ-40: do the drawing, the SBML and the PWML export still run on the payload after the stage? (kit not usable: output_checks is not in this tree)
Per study run: payload before / after apply_output_stages (warm on-disk cache, offline), then G.generate svg / sbml / pwml on both.
Writes docs/output_quality/evidence/OQ-40/render_check.json."""
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_RHEA_ANCHORING"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-40/src")
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.service.final_payload_stages import apply_output_stages  # noqa: E402
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
OUT = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")


def build(fm, rd):
    big = build_big_payload(fm)
    export, meta = G.export_options_from_run(rd), read_run_meta(rd)
    kw = dict(export=export, meta=meta, offline=True, run_dir=rd)
    res = {}
    for kind in ("svg", "sbml", "pwml"):
        try:
            data = G.generate(big, DEFAULT, kind, **kw)
            res[kind] = data.decode("utf-8", errors="replace") if isinstance(data, (bytes, bytearray)) else str(data)
        except Exception as e:  # noqa: BLE001
            res[kind] = None
            res[kind + "_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return res


def sbml_numbers(x):
    if not x:
        return None
    try:
        import libsbml
        doc = libsbml.readSBMLFromString(x)
        errs = doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) if hasattr(libsbml, "LIBSBML_SEV_ERROR") else doc.getNumErrors()
        m = doc.getModel()
        return {"errors": errs, "species": m.getNumSpecies() if m else None, "reactions": m.getNumReactions() if m else None}
    except Exception as e:  # noqa: BLE001
        return {"libsbml": f"{type(e).__name__}: {e}", "species_tags": len(re.findall(r"<species ", x)), "reaction_tags": len(re.findall(r"<reaction ", x))}


out = {}
for slug, rel in RUNS.items():
    rd = str(LEGS / rel)
    fm = json.loads((Path(rd) / "final_mapped.json").read_text(encoding="utf-8"))
    paper = Path(rd).parent / "01_source_text.txt"
    after = copy.deepcopy(fm)
    t0 = time.time()
    rep = apply_output_stages(after, {"offline": True, "fetcher": None, "cache": Cache("C:/t/vis-runs/scratch/oq/OQ-40/clean_model_cache_oq40"), "today": "2026-12-10", "paper_text": paper.read_text(encoding="utf-8", errors="replace") if paper.is_file() else None})
    rec = {"stage_seconds": round(time.time() - t0, 1), "stage_report": {k: v for k, v in rep.get("reaction_anchoring", {}).items() if k not in ("details",)}}
    b, a = build(fm, rd), build(after, rd)
    for tag, r in (("before", b), ("after", a)):
        rec[tag] = {"svg_bytes": len(r["svg"] or ""), "pwml_bytes": len(r["pwml"] or ""), "sbml": sbml_numbers(r["sbml"]),
                    **{k: v for k, v in r.items() if k.endswith("_error")}}
    names = sorted({c["name"] for c in (after.get("entities", {}).get("compounds") or []) if c.get("db_added")})
    rec["compound_rows_added_by_stage"] = names
    rec["added_names_in_sbml"] = {n: (n in (a["sbml"] or "")) for n in names}
    rec["added_names_in_svg"] = {n: (n in (a["svg"] or "")) for n in names}
    out[slug] = rec
    print(slug, json.dumps(rec, ensure_ascii=False)[:900], flush=True)
(OUT / "render_check_r4.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
