"""Write pathway.pwml from pwml_ready.json, with xml.etree only.

The writer reads the profiled payload and nothing else (no lookups, no checks, no build code). It makes no
biology decision: every change PathWhiz needs was made, and recorded, by the profile. Element and section
order follows a real PathBank export (docs/pwml_recovery_sprint/pathwhiz_review/IMPORT-SET/*.pwml);
the plural-to-singular tag table is from src/t2pw/pwml/writer.py:406-470 at 7d6d9dce.
"""
from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Sections inside <pathway-visualization>, in PathBank's order.
SECTIONS = (
    "cell-types", "species", "subcellular-locations", "tissues", "biological-states", "bounds", "compounds",
    "element-collections", "nucleic-acids", "proteins", "protein-complexes", "reactions",
    "reaction-coupled-transports", "transports", "interactions", "bound-visualizations", "compound-locations",
    "element-collection-locations", "nucleic-acid-locations", "protein-locations",
    "protein-complex-visualizations", "edges", "reaction-visualizations",
    "reaction-coupled-transport_visualizations", "transport-visualizations", "interaction-visualizations",
    "sub-pathway-visualizations", "vacuous-compound-visualizations", "vacuous-edge-visualizations",
    "vacuous-nucleic-acid-visualizations", "vacuous-element-collection-visualizations",
    "vacuous-protein-visualizations", "drawable-element-locations", "membrane-visualizations",
    "label-locations", "zoom-visualizations",
)

_SINGULAR = {
    "species": "species", "protein-complexes": "protein-complex", "protein_complex-proteins": "protein-complex-protein",
    "reaction-coupled-transport_visualizations": "reaction-coupled-transport-visualization",
    "reaction_compound_visualizations": "reaction-compound-visualization",
    "reaction_enzyme_visualizations": "reaction-enzyme-visualization",
    "reaction_nucleic_acid_visualizations": "reaction-nucleic-acid-visualization",
    "transport_compound_visualizations": "transport-compound-visualization",
    "transport_transporter_visualizations": "transport-transporter-visualization",
    "protein_complex_protein_visualizations": "protein-complex-protein-visualization",
    "protein_complex_compound_visualizations": "protein-complex-compound-visualization",
    "interaction_compound_visualizations": "interaction-compound-visualization",
    "interaction_protein_complex_visualizations": "interaction-protein-complex-visualization",
    "interaction_nucleic_acid_visualizations": "interaction-nucleic-acid-visualization",
    "interaction_element_collection_visualizations": "interaction-element-collection-visualization",
    "ec-numbers": "ec-number", "synonyms": "synonym", "sub-pathways": "sub-pathway", "references": "reference",
}

UNTYPED = {"x", "y", "width", "height", "zindex"}  # bound-visualization children carry no type attribute in PathBank


def singular(tag: str) -> str:
    if tag in _SINGULAR:
        return _SINGULAR[tag]
    if tag.endswith("ies"):
        return tag[:-3] + "y"
    return tag[:-1] if tag.endswith("s") else tag


NIL_INTEGER = {"tissue-id", "cell-type-id", "subcellular-location-id", "species-id", "biological-state-id",
               "compound-id", "protein-id", "protein-complex-id", "nucleic-acid-id", "reaction-id", "transport-id",
               "interaction-id", "edge-id", "parent-id", "element-collection-id", "membrane-visualization-id",
               "left-biological-state-id", "right-biological-state-id", "drawable-element-location-id"}


def add(parent: ET.Element, tag: str, value: Any, untyped: bool = False) -> ET.Element:
    """One child element. dict -> children in order; list -> repeated singular children; None -> nil."""
    el = ET.SubElement(parent, tag)
    if isinstance(value, dict):
        for k, v in value.items():
            add(el, k, v, untyped)
    elif isinstance(value, list):
        for v in value:
            if isinstance(v, dict):
                add(el, singular(tag), v, untyped)
            else:
                ET.SubElement(el, singular(tag)).text = str(v)
    elif value is None:
        el.set("nil", "true")
        if tag in NIL_INTEGER:  # PathBank exports keep the type on empty integer references
            el.set("type", "integer")
    elif isinstance(value, bool):
        el.set("type", "boolean")
        el.text = "true" if value else "false"
    elif isinstance(value, int):
        if not (untyped and tag in UNTYPED):
            el.set("type", "integer")
        el.text = str(value)
    else:
        el.text = str(value)
    return el


class Ids:
    """Integer ids: fixed ranges for the main kinds (as PathBank exports do), one counter for the rest."""

    def __init__(self) -> None:
        self.rest = itertools.count(1)
        self.ranges = {k: itertools.count(v) for k, v in
                       (("compound", 20001), ("protein", 30001), ("complex", 40001),
                        ("reaction", 50001), ("nucleic", 60001))}
        self.used: set[int] = set()

    def next(self, kind: str | None = None) -> int:
        it = self.ranges.get(kind or "", self.rest)
        n = next(it)
        while n in self.used:
            n = next(it)
        self.used.add(n)
        return n

    def take(self, n: int) -> int | None:
        if n in self.used:
            return None
        self.used.add(n)
        return n


class Doc:
    """The sections being filled, the id maps, and the drawing positions."""

    def __init__(self, ready: dict) -> None:
        self.r = ready
        self.p = ready.get("pwml") or {}
        self.ids = Ids()
        self.sec: dict[str, list] = {s: [] for s in SECTIONS}
        self.num: dict[str, int] = {}          # slim element id or place key -> integer id
        self.kind: dict[str, str] = {}         # slim id -> Compound / NucleicAcid / Protein / ProteinComplex
        self.state: dict[str, int] = {}        # place key -> biological state id
        self.species_id = 1
        self.width = 1300
        self.height = 400

    def by_id(self) -> dict[str, dict]:
        out = {}
        for k in ("compounds", "proteins", "reactions", "transports", "regulations"):
            for el in self.r.get(k) or []:
                out[el["id"]] = el
        return out


def build(ready: dict) -> ET.Element:
    from .writer_entities import entities
    from .writer_processes import processes

    doc = Doc(ready)
    entities(doc)
    processes(doc)
    root = ET.Element("super-pathway-visualization", {"xmlns:option": "urn:pathwhiz-option"})
    add(root, "named-for-id", 1)
    add(root, "named-for-type", "Pathway")
    add(root, "cached-name", ready.get("name") or "")
    add(root, "cached-description", f"T2PW slim draft of {ready.get('name') or 'a pathway'}")
    add(root, "cached-subject", "Metabolic")
    add(root, "pw-id", "PW000000")
    ctxs = ET.SubElement(root, "pathway-visualization-contexts")
    ctx = ET.SubElement(ctxs, "pathway-visualization-context")
    add(ctx, "position", "Center")
    add(ctx, "id", "PathwayVisualizationContext1")
    pv = ET.SubElement(ctx, "pathway-visualization")
    add(pv, "height", doc.height)
    add(pv, "width", doc.width)
    add(pv, "background-color", "#FFFFFF")
    add(pv, "id", "PathwayVisualization1")
    add(pv, "pathway", {"id": 1, "name": ready.get("name") or "", "description": "", "subject": "Metabolic",
                        "species-id": doc.species_id, "sub-pathways": [], "references": []})
    for s in SECTIONS:
        add(pv, s, doc.sec[s], untyped=(s == "bound-visualizations"))
    return root


def write_pwml(ready: dict, path: Path) -> Path:
    root = build(ready)
    ET.indent(root, space="  ")
    Path(path).write_bytes(b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8"))
    return Path(path)
