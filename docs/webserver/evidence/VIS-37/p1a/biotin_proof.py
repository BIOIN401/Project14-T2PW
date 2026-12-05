"""biotin_proof.py <tree src> <out json>: the six formats of the biotin run through generate(), SBML check, selfcheck, 4 styles."""
import json
import sys
from pathlib import Path

src, outp = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, src)
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import big_from_run  # noqa: E402
from t2pw.vision.view import DEFAULT  # noqa: E402
from t2pw.clean_model.builder import read_run_meta  # noqa: E402

RD = "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict"
res = {"tree": src, "formats": {}}
big = big_from_run(RD)
export, meta = G.export_options_from_run(RD), read_run_meta(RD)
outs = {}
for fmt in ("pwml", "sbml", "kgml", "sbgn", "svg", "html"):
    try:
        b = G.generate(big, DEFAULT, fmt, export=export, meta=meta, offline=True, run_dir=RD)
        outs[fmt] = b
        res["formats"][fmt] = {"bytes": len(b)}
    except Exception as e:  # noqa: BLE001
        res["formats"][fmt] = {"error": repr(e)[:400]}
print(json.dumps(res["formats"], indent=1)[:1500], flush=True)

for _f, _b in outs.items():
    (outp.parent / ("biotin." + _f)).write_bytes(_b)
if "sbml" in outs:
    import libsbml
    d = libsbml.readSBMLFromString(outs["sbml"].decode("utf-8"))
    errs = [d.getError(i) for i in range(d.getNumErrors())]
    res["sbml_read_errors"] = [e.getMessage()[:200] for e in errs if e.getSeverity() >= 2]
    d.checkConsistency()
    cons = [d.getError(i) for i in range(d.getNumErrors())]
    res["sbml_errors"] = sum(1 for e in cons if e.getSeverity() >= 2)
    res["sbml_error_msgs"] = [e.getMessage()[:200] for e in cons if e.getSeverity() >= 2][:5]
    txt = outs["sbml"].decode("utf-8")
    import re
    m = re.search(r"unusedEntities[^<]*(<[^>]*>)*[^<]*", txt)
    res["unused_listed"] = {k: (k.lower() in (m.group(0).lower() if m else "")) for k in ("kapa", "dethiobiotin", "7-keto-8-aminopelargonic")}
    res["unusedEntities_present"] = "unusedEntities" in txt
    i = txt.find("unusedEntities")
    res["unused_snippet"] = txt[i - 40:i + 1200] if i >= 0 else ""

# the drawing model and the 4 styles
from t2pw.service.final_payload import effective_pathway_name  # noqa: E402
from t2pw.vision.drawing_model import from_payload  # noqa: E402
from t2pw.vision import diagram as D  # noqa: E402
kept = G._kept(__import__("t2pw.vision.view", fromlist=["view"]).view(big, DEFAULT), export)
dm, rep = from_payload(kept, effective_pathway_name(kept, "Generated Pathway"))
res["folds"] = rep["merged_named_rows"]
res["report"] = {k: v for k, v in rep.items() if k != "merged_named_rows"}
res["counts"] = {"entities": {k: len(v) for k, v in dm["entities"].items()}, "reactions": len(dm["processes"]["reactions"]),
                 "transports": len(dm["processes"]["transports"]), "interactions": len(dm["processes"]["interactions"])}
res["styles"] = {}
for name, st in (("auto", None), ("bands", "bands"), ("cell", "cell"), ("spine", "spine")):
    try:
        style, svg, m, lay = D._draw(dm, st)
        res["styles"][name] = {"drawn": style, "svg_bytes": len(svg), "W": round(lay["W"]), "H": round(lay["H"]),
                               "selfcheck": D.selfcheck(dm, svg)}
    except Exception as e:  # noqa: BLE001
        res["styles"][name] = {"error": repr(e)[:400]}
if "svg" in outs:
    res["selfcheck_generate_svg"] = D.selfcheck(dm, outs["svg"].decode("utf-8"))
    res["svg_has_metadata"] = b"<metadata" in outs["svg"] and b"merged_named_rows" in outs["svg"]
    (outp.parent / "biotin.svg").write_bytes(outs["svg"])
outp.parent.mkdir(parents=True, exist_ok=True)
outp.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k not in ("unused_snippet",)}, indent=1, ensure_ascii=False)[:4000])
