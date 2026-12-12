"""OQ-50 round 6: an enzyme the payload locates only through a database-grounded row keeps that place as text.

artemisinin ADH1 (twice) and FPS: "cytosolic state" from the gap resolver (database_grounded, support indirect). The step states no place, so the
enzyme is drawn in "location not stated" (Ruling 15), but the known place was lost. Now the drawing's tooltip and the SBML annotation both say
"cytosol (from database)": one string, made once by resolve_model (rec["place_note"]).
"""
from __future__ import annotations

from test_oq_50_one_model import NS, _drawing, _payload, _root

from t2pw.vision import diagram

DB = [{"stage": "gap_resolution", "origin": "database_grounded", "support": "indirect", "review_required": False, "sources": [], "uncertainty": ""}]
NOTE = "cytosol (from database)"


def _p(lineage=DB, step_state=None):
    row = {"protein": "E", "biological_state": "cyt", **({"provenance_lineage": lineage} if lineage else {})}
    step = {"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "E"}], **({"biological_state": step_state} if step_state else {})}
    return _payload(proteins=["E"], states=[{"name": "cyt", "species": "Homo sapiens", "subcellular_location": "cytosol"}], locations=("cytosol",),
                    element_locations={"compound_locations": [], "protein_locations": [row]}, reactions=[step])


def _enzyme(dm):
    return next(r for r in dm["entities"]["proteins"] if r["name"] == "E")


def test_the_drawing_and_the_sbml_both_say_the_known_place():
    p = _p()
    assert _enzyme(_drawing(p)).get("place_note") == NOTE
    svg = diagram.render_svg(_drawing(p))
    assert "known place: " + NOTE in svg  # the node's tooltip
    root = _root(p)
    notes = [e.text for e in root.iter() if e.tag.endswith("}knownPlace")]
    assert notes == [NOTE]
    assert "Known place: %s." % NOTE in "".join(e.text or "" for e in root.iter() if e.tag.endswith("}p"))


def test_an_enzyme_drawn_in_its_known_place_has_no_note():
    p = _p(step_state="cyt")  # the step states the place the enzyme is known in
    assert "place_note" not in _enzyme(_drawing(p))
    assert not [e for e in _root(p).iter() if e.tag.endswith("}knownPlace")]


def test_a_stated_known_place_is_not_called_from_database():
    p = _p(lineage=None)  # the paper's own location row: firm, so the note names the place and nothing about a database (OQ-50 round 7, S1)
    assert _enzyme(_drawing(p)).get("place_note") == "cytosol"
    assert "known place: cytosol</title>" in diagram.render_svg(_drawing(p))
    assert [e.text for e in _root(p).iter() if e.tag.endswith("}knownPlace")] == ["cytosol"]
