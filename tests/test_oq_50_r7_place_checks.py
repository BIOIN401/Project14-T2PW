"""OQ-50 round 7 (review 4, S2 and coordinator ruling 1): the output checks see a complex transporter's member places (B2), a transporter in several
places of one cell type written "location not stated" (B3), and any stated place the SBML neither writes nor notes (invariants:stated_place_kept)."""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

from test_oq_50_one_model import _payload
from test_oq_50_r7_b2_complex_transporter import _cx
from test_oq_50_r7_b3_transporter_cell import _p as _cell

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.vision.checks import output_checks as O


def _text(p):
    return X.sbml_text(build_from_payload(copy.deepcopy(p), {}))


def _move(text, species, to_name):
    root = ET.fromstring(text.encode("utf-8"))
    ns = "{" + root.tag[1:root.tag.index("}")] + "}"
    cid = next(c.get("id") for c in root.iter(ns + "compartment") if c.get("name") == to_name)
    for s in root.iter(ns + "species"):
        if s.get("name") == species:
            s.set("compartment", cid)
    return ET.tostring(root, encoding="unicode")


def test_a_complex_transporter_written_off_its_members_place_is_an_error():
    p = _cx([("M1", "mito"), ("M2", "mito")])
    assert O.transporter_places(p, _text(p)) == []
    f = O.transporter_places(p, _move(_text(p), "CX", "cytosol"))
    assert [x["check"] for x in f] == ["invariants:transporter_place"] and "'CX'" in f[0]["detail"]


def test_the_sbml_place_must_hold_the_payloads_words_not_the_other_way_round():
    assert O._in_place("plasma membrane", "Bacillus subtilis plasma membrane")  # the SBML adds an organism
    assert not O._in_place("plasma membrane", "extracellular") and not O._in_place("Bacillus subtilis plasma membrane", "membrane")


def test_several_places_of_one_cell_type_written_not_stated_is_an_error():
    ok = _cell()
    assert O.transporter_places(ok, _text(ok)) == []
    f = O.transporter_places(ok, _text(_cell(other_ct="Type II cells")))  # an SBML that wrote the transporter "location not stated"
    assert [x["check"] for x in f] == ["invariants:transporter_place"] and "one cell type" in f[0]["detail"]


def _row(state="mito", extra=None):
    return _payload(compounds=["A", "B"], proteins=["E"],
                    reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "cytosol", "enzymes": [{"entity": "E"}]}],
                    element_locations={"compound_locations": [], "protein_locations": [{"protein": "E", "biological_state": state, **(extra or {})}]})


def test_a_stated_place_the_sbml_writes_or_notes_is_kept():
    p = _row()  # E is stated in the mitochondrion, its step is in the cytosol: the SBML says it in the species note
    assert O.stated_place_kept(p, _text(p)) == []


def test_a_stated_place_the_sbml_neither_writes_nor_notes_is_an_error():
    p = _row()
    t = _text(p)
    root = ET.fromstring(t.encode("utf-8"))
    for e in list(root.iter()):  # drop the note, as the round-6 head did for a stated place
        for c in list(e):
            if c.tag.endswith("}knownPlace"):
                e.remove(c)
    f = O.stated_place_kept(p, ET.tostring(root, encoding="unicode"))
    assert [x["check"] for x in f] == ["invariants:stated_place_kept"] and "'mitochondrion'" in f[0]["detail"]


def test_a_gap_made_place_is_not_judged_here():
    p = _row(extra={"provenance_lineage": [{"stage": "gap_resolution", "origin": "database_grounded", "support": "indirect"}]})
    assert O.stated_place_kept(p, _text(p)) == []
