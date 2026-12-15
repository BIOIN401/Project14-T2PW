"""Check a written pathway.pwml: it parses, its sections are in PathBank's order, every id it points at
exists, and every item has the child tags a real PathBank export has for that item.

Ported from src/t2pw/pwml/validate.py:269-350 at 7d6d9dce (repair_tree), with xml.etree in place of lxml.
The old code repaired the tree; here the writer is ours, so a gap is reported and nothing is changed.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from .writer_xml import SECTIONS

ROOT_CHILDREN = ("named-for-id", "named-for-type", "cached-name", "cached-description", "cached-subject",
                 "pw-id", "pathway-visualization-contexts")
PV_HEAD = ("height", "width", "background-color", "id", "pathway")
# Which section a reference tag points into.
REFS = {
    "species-id": "species", "subcellular-location-id": "subcellular-locations", "cell-type-id": "cell-types",
    "tissue-id": "tissues", "biological-state-id": "biological-states",
    "left-biological-state-id": "biological-states", "right-biological-state-id": "biological-states",
    "compound-id": "compounds", "nucleic-acid-id": "nucleic-acids", "protein-id": "proteins",
    "protein-complex-id": "protein-complexes", "reaction-id": "reactions", "transport-id": "transports",
    "interaction-id": "interactions", "edge-id": "edges", "compound-location-id": "compound-locations",
    "nucleic-acid-location-id": "nucleic-acid-locations", "protein-location-id": "protein-locations",
    "protein-complex-visualization-id": "protein-complex-visualizations",
}
ELEMENT_TYPE = {"Compound": "compounds", "NucleicAcid": "nucleic-acids", "Protein": "proteins",
                "ProteinComplex": "protein-complexes"}
REFERENCE = Path(__file__).resolve().parents[3] / "reference/PW000001.pwml"


def _pv(root: ET.Element) -> ET.Element | None:
    return root.find("pathway-visualization-contexts/pathway-visualization-context/pathway-visualization")


def _ids(pv: ET.Element) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for sec in pv:
        out[sec.tag] = {(item.findtext("id") or "").strip() for item in sec}
    return out


def signature(path: Path) -> dict[str, set[str]]:
    """Child tags each section's items carry in a reference export (the union over its items)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if "xmlns:option" not in text:  # PathBank exports use option: without declaring it
        text = text.replace("<super-pathway-visualization", '<super-pathway-visualization xmlns:option="urn:pathwhiz-option"', 1)
    try:
        pv = _pv(ET.fromstring(text.encode("utf-8")))
    except ET.ParseError:
        return {}
    sig: dict[str, set[str]] = {}
    if pv is None:
        return sig
    for sec in pv:
        for item in sec:
            sig.setdefault(sec.tag, set()).update(c.tag for c in item)
    return sig


def validate(path: Path, reference: Path | None = REFERENCE) -> list[str]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        return [f"not well-formed XML: {e}"]
    problems: list[str] = []
    if root.tag != "super-pathway-visualization":
        problems.append(f"root is {root.tag}")
    tags = [c.tag for c in root]
    if tags != list(ROOT_CHILDREN):
        problems.append(f"root children are {tags}")
    pv = _pv(root)
    if pv is None:
        return problems + ["no pathway-visualization"]
    order = [c.tag for c in pv]
    if tuple(order[:len(PV_HEAD)]) != PV_HEAD:
        problems.append(f"pathway-visualization starts {order[:5]}")
    if tuple(order[len(PV_HEAD):]) != SECTIONS:
        problems.append("sections are missing or out of PathBank's order")
    ids = _ids(pv)
    for sec in pv:
        if sec.tag not in SECTIONS:
            continue
        seen = [(item.findtext("id") or "").strip() for item in sec]
        if len(seen) != len(set(seen)):
            problems.append(f"{sec.tag} has repeated ids")
    for el in pv.iter():
        target = REFS.get(el.tag)
        if target and el.get("nil") != "true" and (el.text or "").strip():
            if el.text.strip() not in ids.get(target, set()):
                problems.append(f"{el.tag} {el.text.strip()} points at nothing in {target}")
        if el.tag in ("element-id",):
            parent_type = None
            for sib in _parent_map(pv).get(el, []):
                if sib.tag == "element-type":
                    parent_type = (sib.text or "").strip()
            sec = ELEMENT_TYPE.get(parent_type or "")
            if sec is None:
                problems.append(f"element-id {el.text} has element-type {parent_type}")
            elif (el.text or "").strip() not in ids.get(sec, set()):
                problems.append(f"element-id {el.text} points at nothing in {sec}")
    if reference is not None and Path(reference).exists():
        sig = signature(Path(reference))
        for sec in pv:
            want = sig.get(sec.tag) if sec.tag in SECTIONS else None
            if not want:
                continue
            for item in sec:
                missing = want - {c.tag for c in item} - OPTIONAL.get(sec.tag, set())
                if missing:
                    problems.append(f"{sec.tag} item {item.findtext('id')} lacks {sorted(missing)}")
                    break
    return problems


# Child tags the reference carries that slim leaves out on purpose (no data for them).
OPTIONAL = {
    "compounds": {"biocyc-id", "chemspider-id", "moldb-inchi", "moldb-iupac", "moldb-average-mass", "moldb-mono-mass",
                  "moldb-alogps-logs", "moldb-donor-count", "moldb-traditional-iupac", "moldb-physiological-charge",
                  "drugbank-metabolite-id", "foodb-id", "pwc-id", "short-name"},
    "protein-locations": {"label-type"},
    "compound-locations": {"font-size"},
}

_PARENTS: dict[int, dict] = {}


def _parent_map(pv: ET.Element) -> dict:
    """element -> its siblings (children of its parent), built once per tree."""
    key = id(pv)
    if key not in _PARENTS:
        _PARENTS.clear()
        _PARENTS[key] = {child: list(parent) for parent in pv.iter() for child in parent}
    return _PARENTS[key]
