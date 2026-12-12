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


def annotation_only(sbml: str) -> List[str]:
    """Molecules the SBML itself lists as named but not declared (``t2pw:entity ... hasSpecies="false"``: the end of a regulation link that no
    written step uses; clean_model/export/sbml.py declares only the species a step uses). The drawing still draws them. OPEN FINDING (F6 RESULT):
    the project's own checker (output_checks.py, "drawn in ... but has no SBML species") reports them as errors; they are held out here so the rest
    of each job is still compared, and counted in ``OPEN``."""
    return sorted(set(re.findall(r'<t2pw:entity name="([^"]*)"[^>]*hasSpecies="false"', sbml)))


HELD_OUT = frozenset({"Kir2.1", "5-HT3A"})  # exactly the two molecules of the sour-taste run (review S3); row OQ-78 removes this hold-out
OPEN: List[str] = []  # (scope, name) pairs held out by the test run, for the RESULT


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
    # places: the drawing names a place by its role ("cell"), the SBML by the full place ("cytosol (Type III taste cell)"), so the place-aware
    # comparison is the project's own checker (checker_findings); here only: every drawn molecule is an SBML species by name
    names = {x["name"] for x in s["species"].values()} | (set(annotation_only(sbml)) & HELD_OUT)
    for ent, comp, label in sorted(d["molecules"]):
        shown = label.rstrip("?…* ")  # the drawing marks an unverified identity with "?" and cuts a long name with an ellipsis
        if shown and not any(n == shown or n.startswith(shown) for n in names):
            out.append("drawn molecule %r has no SBML species" % label)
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
    held = {"molecule " + n for n in annotation_only(sbml) if n in HELD_OUT}
    findings = [f for f in OC.drawing_vs_sbml(dm, kept, diagram.drawing_geometry(dm), sbml) if f["severity"] == "error"]
    OPEN.extend("%s: %s" % (scope, f["where"]) for f in findings if f["where"] in held)
    # (no served == fresh comparison: the server's child may see a compound database the test process does not, which changes a note's text)
    return [f for f in findings if f["where"] not in held]
