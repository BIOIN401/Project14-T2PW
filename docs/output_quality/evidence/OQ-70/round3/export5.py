"""OQ-70: export the SBML of the four study pathways the way the server does (the kit's route), validate it, count it.
usage: export4.py <outdir> <payload-source: r6|final_mapped>   (r6 = OQ-40 replay_r6 payload_after.json, anchoring on)"""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.environ.get("OQ70_TREE", "C:/t/oq/OQ-70") + "/src")  # -I drops PYTHONPATH: the tree is put on the path here
outdir = Path(sys.argv[1])
src = sys.argv[2] if len(sys.argv) > 2 else "r6"
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
        "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
        "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}
R6 = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r6")
core = "{http://www.sbml.org/sbml/level3/version2/core}"
t2 = "{urn:t2pw:clean-model:1}"


def libsbml_check(text):
    import libsbml
    doc = libsbml.readSBMLFromString(text)
    doc.checkConsistency()
    errs, warns = Counter(), Counter()
    msgs = {}
    for i in range(doc.getNumErrors()):
        e = doc.getError(i)
        (errs if e.getSeverity() >= 2 else warns)[e.getErrorId()] += 1
        msgs.setdefault(e.getErrorId(), e.getMessage()[:160].replace("\n", " "))
    return dict(errs), dict(warns), msgs


out = {}
for slug, rd in RUNS.items():
    rdir = LEGS / rd
    fm = json.loads((R6 / slug / "payload_after.json").read_text(encoding="utf-8") if src == "r6" else (rdir / "final_mapped.json").read_text(encoding="utf-8"))
    if os.environ.get("OQ70_ADD_TRANSPORTER"):  # the study payloads have no transporter before OQ-20: add one to the first transport of each
        prots = [p["name"] for p in fm["entities"].get("proteins", []) if p.get("name")]
        trs = fm["processes"].get("transports") or []
        if prots and trs:
            trs[0]["transporters"] = [{"entity": prots[0], "entity_type": "protein", "role": "transporter", "provenance": "extracted"}]
    if os.environ.get("OQ70_STAGES"):  # the kit's route: the output stages of this tree (OQ-20 and later) on the payload
        from t2pw.service.final_payload_stages import apply_output_stages
        ctx = {"offline": True}
        paper = rdir.parent / "01_source_text.txt"
        if paper.is_file():
            ctx["paper_text"] = paper.read_text(encoding="utf-8", errors="replace")
        apply_output_stages(fm, ctx)
    big = build_big_payload(fm, run_dir=str(rdir))  # round 3: the real route (big_from_run) carries the rows OQ-20 puts back
    export, meta = G.export_options_from_run(str(rdir)), read_run_meta(str(rdir))
    kw = dict(export=export, meta=meta, offline=True, run_dir=str(rdir))
    sbml = G.generate(big, DEFAULT, "sbml", **kw).decode("utf-8")
    d = outdir / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / "served.sbml").write_text(sbml, encoding="utf-8")
    (d / "final_payload.json").write_text(json.dumps(fm, ensure_ascii=False), encoding="utf-8")
    root = ET.fromstring(sbml.encode("utf-8"))
    model = root.find(core + "model")
    refs = list(model.iter(core + "speciesReference"))
    stoich = Counter()
    for r in refs:
        a = r.find(core + "annotation/" + t2 + "stoichiometry")
        stoich[(a.get("source") if a is not None and a.get("state") == "stated" else "unstated")] += 1
    mods = Counter()
    for m in model.iter(core + "modifierSpeciesReference"):
        mods[m.get("sboTerm")] += 1
    errs, warns, msgs = libsbml_check(sbml)
    sc = model.find(core + "annotation/" + t2 + "info/" + t2 + "statedCounts")
    out[slug] = {"species": len(list(model.iter(core + "species"))), "reactions": len(list(model.iter(core + "reaction"))),
                 "compartments": len(list(model.iter(core + "compartment"))), "speciesReferences": len(refs), "coefficients": dict(stoich),
                 "modifiers_by_sbo": dict(mods), "libsbml_errors": errs, "libsbml_warnings": warns, "warning_text": msgs,
                 "statedCounts": dict(sc.attrib) if sc is not None else None,
                 "interactions": len(list(model.iter(t2 + "interaction"))), "bytes": len(sbml)}
    lay = "{http://www.sbml.org/sbml/level3/version1/layout/version1}"
    sg = {g.get(lay + "species") for g in model.iter(lay + "speciesGlyph")}
    rg = {g.get(lay + "reaction") for g in model.iter(lay + "reactionGlyph")}
    out[slug]["species_without_glyph"] = sorted(s.get("id") for s in model.iter(core + "species") if s.get("id") not in sg)
    out[slug]["reactions_without_glyph"] = sorted(r.get("id") for r in model.iter(core + "reaction") if r.get("id") not in rg)
    byprov = Counter()
    for m in model.iter(core + "modifierSpeciesReference"):
        pv = m.find(core + "annotation/" + t2 + "info/" + t2 + "provenance")
        byprov[(m.get("sboTerm"), pv.get("label") if pv is not None else "MISSING")] += 1
    out[slug]["modifiers_by_sbo_and_provenance"] = {"%s/%s" % k: v for k, v in sorted(byprov.items())}
    out[slug]["regulator_modifiers_with_interaction"] = sum(1 for m in model.iter(core + "modifierSpeciesReference") if m.find(core + "annotation/" + t2 + "info/" + t2 + "regulation") is not None)
    out[slug]["db_added_species"] = sum(1 for s in model.iter(core + "species") if s.find(core + "annotation/" + t2 + "info/" + t2 + "dbAdded") is not None)
    out[slug]["mentioned_not_placed"] = [int(x.get("count")) for x in model.iter(t2 + "mentionedNotPlaced")]
    print(slug, json.dumps(out[slug], ensure_ascii=False)[:1500], flush=True)
(outdir / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
