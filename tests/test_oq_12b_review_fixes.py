"""OQ-12b review 3: S3 (an unused entity, such as the unwrapped 5-HT3 receptor, says it has no database id in the SBML) and S4 (the self-check counts only the boxes the view draws)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from t2pw.vision import diagram

import test_oq_60_drawing_completeness as T60
from test_vis30_sbml_export import NS, doc, payload


def _unused(flagged):
    p = payload()
    p["entities"]["proteins"].append({"name": "LoneProt", "uniprot": "P33333", "identity_status": "verified", **({"no_database_id": True} if flagged else {})})
    listing = doc(p).find("s:model/s:annotation/t:info/t:unusedEntities", NS)
    return {e.get("name"): e for e in listing.findall("t:entity", NS)}


def test_s3_an_unused_entity_without_a_database_id_says_so_in_the_sbml():
    got = _unused(True)
    assert "LoneProt" in got and [n.text for n in got["LoneProt"].findall("t:noDatabaseId", NS)] == ["no UniProt id in the data"]
    assert got["Idle"].find("t:noDatabaseId", NS) is None  # an unused entity that has its id is not flagged


def test_s3_an_unused_entity_with_an_id_is_not_flagged():
    assert _unused(False)["LoneProt"].find("t:noDatabaseId", NS) is None


def test_s4_a_default_place_without_a_box_in_the_view_is_not_an_error():
    p = T60.payload()
    p["biological_states"].append({"name": "idle state", "subcellular_location": "nucleus", "subcellular_location_is_default": True})
    p["entities"]["subcellular_locations"].append({"name": "nucleus"})
    dm, rep, svg, root = T60.draw(p)
    assert "place not stated" not in " ".join(T60.view_core(root).itertext())  # no drawn box is a default
    T60.ok(dm, svg)


def test_s4_a_drawn_default_box_without_its_caption_is_still_an_error():
    q = T60.payload()
    q["biological_states"][0]["subcellular_location_is_default"] = True
    dm, rep, svg, root = T60.draw(q)
    T60.ok(dm, svg)
    for el in root.iter():  # take the caption out of the drawing (it may be split over several text nodes)
        for part in ("text", "tail"):
            if "place not stated" in (getattr(el, part) or "") or (getattr(el, part) or "").strip() == "paper (default)":
                setattr(el, part, "")
    bad = ET.tostring(root, encoding="unicode")
    assert any("does not say so in its caption" in f for f in diagram.selfcheck(dm, bad)["failures"])
