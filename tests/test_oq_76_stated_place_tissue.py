"""OQ-76 (b): stated_place_kept judges a place stated as a cell type or a tissue (a state whose subcellular location is only "cell"), and an entity
with no species of that name must be listed under unusedEntities, else it vanished from the SBML."""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

from test_oq_50_one_model import _payload

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.vision.checks import output_checks as O

_STATES = [{"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"},
           {"name": "liver state", "species": "Homo sapiens", "subcellular_location": "cell", "tissue": "liver"},
           {"name": "hep state", "species": "Homo sapiens", "subcellular_location": "cell", "cell_type": "hepatocyte", "tissue": "liver"}]


def _p(state="liver state", unused=False):
    comps = ["A", "B"] + (["U"] if unused else [])
    return _payload(compounds=comps, proteins=["E"], states=copy.deepcopy(_STATES), locations=("cytosol",),
                    reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "cytosol", "enzymes": [{"entity": "E"}]}],
                    element_locations={"compound_locations": [{"compound": "U", "biological_state": state}] if unused else [],
                                       "protein_locations": [{"protein": "E", "biological_state": state}]})


def _text(p):
    return X.sbml_text(build_from_payload(copy.deepcopy(p), {}))


def _strip(text, tag):
    root = ET.fromstring(text.encode("utf-8"))
    for e in list(root.iter()):
        for c in list(e):
            if c.tag.endswith("}" + tag):
                e.remove(c)
    return ET.tostring(root, encoding="unicode")


def test_the_place_is_the_cell_type_then_the_tissue_when_the_location_is_only_cell():
    s = O._state_places(_p())
    assert [s[O._k(n)][0] for n in ("liver state", "hep state", "cytosol")] == ["liver", "hepatocyte", "cytosol"]


def test_a_tissue_place_the_sbml_neither_writes_nor_notes_is_an_error():
    p = _p()
    assert O.stated_place_kept(p, _text(p)) == []
    f = O.stated_place_kept(p, _strip(_text(p), "knownPlace"))
    assert [x["check"] for x in f] == ["invariants:stated_place_kept"] and "'liver'" in f[0]["detail"]


def test_a_cell_type_place_is_judged_too():
    p = _p("hep state")
    f = O.stated_place_kept(p, _strip(_text(p), "knownPlace"))
    assert [x["check"] for x in f] == ["invariants:stated_place_kept"] and "'hepatocyte'" in f[0]["detail"]


def test_a_stated_entity_that_is_neither_a_species_nor_an_unused_entity_is_an_error():
    p = _p(unused=True)
    t = _text(p)
    assert O.stated_place_kept(p, t) == []  # U is no step's: it is listed under unusedEntities
    f = O.stated_place_kept(p, _strip(t, "unusedEntities"))
    assert [x["check"] for x in f] == ["invariants:stated_place_kept"] and "no species and no unused entity" in f[0]["detail"] and "'U'" in f[0]["detail"]


def test_an_unused_entity_written_in_another_place_than_the_paper_states_is_an_error():
    import re
    p = _p(unused=True)
    t = _text(p)
    assert re.search(r'<[^>]*entity[^>]*name="U"[^>]*unusedIn="[^"]*"', t)
    f = O.stated_place_kept(p, re.sub(r'(<[^>]*entity[^>]*name="U"[^>]*unusedIn=")[^"]*"', r'\1nucleus"', t))
    assert [x["check"] for x in f] == ["invariants:stated_place_kept"] and "'nucleus'" in f[0]["detail"] and "'U'" in f[0]["detail"]
