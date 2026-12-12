"""F6 test helper: do the SVG a visitor was shown and the SBML file they downloaded say the same?

Reads only the two served files (steps, drawn molecules with their place, regulation links), and, from the job's own
stored payload, asks the project's own checker (``output_checks.drawing_vs_sbml``) the same question again.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

SVG = "{http://www.w3.org/2000/svg}"


def _cls(el) -> List[str]:
    return (el.get("class") or "").split()


def svg_facts(svg: str) -> Dict[str, Any]:
    """What the drawing shows: its step junctions (label, kind), its molecules as (name, place), how many regulation links."""
    root = ET.fromstring(svg)
    steps, mols, links = set(), set(), 0
    for el in root.iter(SVG + "g"):
        c = _cls(el)
        if "jn" in c and el.get("data-k"):
            steps.add(el.get("data-p"))
        elif "n" in c and el.get("data-ent"):
            label = "".join(t.text or "" for t in el.iter(SVG + "text")) if el.find(SVG + "text") is not None else ""
            mols.add((el.get("data-ent"), el.get("data-comp") or "", re.sub(r"\s+", " ", label).strip()))
    for el in root.iter(SVG + "path"):
        if el.get("data-ik") is not None:
            links += 1
    meta = root.find(SVG + "metadata")
    return {"steps": steps, "molecules": mols, "links": links, "metadata": (meta.text or "") if meta is not None else ""}


def sbml_facts(sbml: str) -> Dict[str, Any]:
    from t2pw.vision.checks.output_checks import sbml_facts as facts
    return facts(sbml)


def agree(svg: str, sbml: str) -> List[str]:
    """Problems found between the two files; an empty list is agreement."""
    d, s = svg_facts(svg), sbml_facts(sbml)
    out: List[str] = []
    sbml_steps = len(s["reactions"])
    # each junction of the drawing is one or more payload steps; the SBML has one reaction per payload step
    if not d["steps"] and sbml_steps:
        out.append("the SBML has %d steps and the drawing none" % sbml_steps)
    if d["steps"] and not sbml_steps:
        out.append("the drawing has %d steps and the SBML none" % len(d["steps"]))
    if len(d["steps"]) > sbml_steps:
        out.append("the drawing has more step junctions (%d) than the SBML has steps (%d)" % (len(d["steps"]), sbml_steps))
    drawn_places = {comp for _, comp, _ in d["molecules"]}
    sbml_places = set(s["compartments"].values())
    if not drawn_places <= sbml_places:
        out.append("drawn in places the SBML does not have: %s" % sorted(drawn_places - sbml_places))
    sbml_pairs = Counter((x["name"], x["comp"]) for x in s["species"].values())
    for ent, comp, label in sorted(d["molecules"]):
        shown = label.rstrip("?…* ")  # the drawing marks an unverified identity with "?" and cuts a long name with an ellipsis
        if shown and not any(name == shown or name.startswith(shown) for (name, c) in sbml_pairs if c == comp):
            out.append("drawn molecule %r in %r has no SBML species there" % (label, comp))
    return out


def checker_findings(out_dir: Path, scope: str, svg: str, sbml: str) -> List[Dict[str, str]]:
    """``drawing_vs_sbml`` of the project's own checker, on the payload the job stored and the SBML that was downloaded;
    and the served SVG must be exactly the drawing that payload gives (nothing older, nothing from another scope)."""
    import os
    from t2pw.clean_model.builder import read_run_meta
    from t2pw.vision import diagram
    from t2pw.vision import generate as G
    from t2pw.vision.checks import output_checks as OC
    from t2pw.vision.payload import big_from_run
    from t2pw.vision.view import view

    big = big_from_run(out_dir)
    spec = G.parse_scope(scope)
    opts, meta = G.export_options_from_run(out_dir), read_run_meta(str(out_dir))
    v = view(big, spec)
    if spec.paper_only:
        v = G._paper_recovered(v)
    for k in ("HOST", "PORT", "USER", "PASSWORD", "SCHEMA"):
        os.environ["PATHBANK_DB_" + k] = ""
    kept = G._kept(v, opts)
    dm = G._dm(kept, opts)[0]
    findings = [f for f in OC.drawing_vs_sbml(dm, kept, diagram.drawing_geometry(dm), sbml) if f["severity"] == "error"]
    fresh = G.generate(big, spec, "svg", export=opts, meta=meta, offline=True, run_dir=str(out_dir)).decode("utf-8")
    if fresh != svg:
        findings.append({"check": "served_svg", "severity": "error", "where": scope,
                         "detail": "the served drawing is not the drawing of the stored payload (%d bytes served, %d drawn now)" % (len(svg), len(fresh))})
    return findings
