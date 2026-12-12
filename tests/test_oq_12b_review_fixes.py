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


def _said(root, text):
    return text in " ".join(T60.view_core(root).itertext())


def test_s4_a_box_for_an_unstated_place_is_never_drawn_without_saying_so():
    """OQ-12b review S4, for the OQ-50 design (ruling 21): a step of a default-place state is drawn in the "location not stated" box, in every style.
    (1) the box carries its label and the self-check is silent; (2) the same drawing with the label taken out, or with the box under a plain name, is an error."""
    q = T60.payload()
    q["biological_states"][0]["subcellular_location_is_default"] = True
    for style in ("bands", "cell", "spine"):
        dm, rep, svg, root = T60.draw(q, style)
        assert any(n.get("data-comp") == "location not stated" for n in root.iter(T60.NS + "g")), style  # a step sits in that box
        assert _said(root, "location not stated"), style
        T60.ok(dm, svg)
        for el in root.iter():  # (2a) take the label out of the drawing
            for part in ("text", "tail"):
                if "location not stated" in (getattr(el, part) or ""):
                    setattr(el, part, "")
        assert any("without its label" in f for f in diagram.selfcheck(dm, ET.tostring(root, encoding="unicode"))["failures"]), style
        root = ET.fromstring(svg)  # (2b) the same drawing, the box under a plain name
        for el in root.iter():
            if el.get("data-comp") == "location not stated":
                el.set("data-comp", "cell")
            for part in ("text", "tail"):
                setattr(el, part, (getattr(el, part) or "").replace("location not stated", "cell"))
        assert diagram.selfcheck(dm, ET.tostring(root, encoding="unicode"))["failures"], style
