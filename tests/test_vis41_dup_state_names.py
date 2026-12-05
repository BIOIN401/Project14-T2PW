"""VIS-41: an entity placed in several places (two states of one name, or two differently named states) is never sent to
"unspecified location" by a step that gives it no location of its own."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X


def st(name, sub):
    return {"name": name, "species": "Homo sapiens", "subcellular_location": sub}


def run(states, placements):
    p = {"biological_states": states,
         "entities": {"species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}], "compounds": [{"name": "A"}, {"name": "B"}], "proteins": []},
         "element_locations": {"compound_locations": [{"compound": c, "biological_state": s} for c, s in placements]},
         "processes": {"reactions": [{"name": "r", "inputs": ["A"], "outputs": ["B"]}], "transports": [], "interactions": []}}
    root = ET.fromstring(X.sbml_text(build_from_payload(p, {})).encode("utf-8"))
    comps = {c.get("id"): c.get("name") for c in root.iter("{%s}compartment" % X.SBML_NS)}
    sp = {s.get("name"): (comps[s.get("compartment")], " ".join("".join(n.itertext()) for n in s.iter("{%s}p" % "http://www.w3.org/1999/xhtml")))
          for s in root.iter("{%s}species" % X.SBML_NS)}
    return sp


def test_same_name_states_at_two_places_the_step_siblings_decide():
    sp = run([st("cyt", "cytosol"), st("S", "cytosol"), st("S", "nucleus")], [("A", "cyt"), ("B", "S")])
    assert sp["B"][0] == "cytosol" and "Placed in cytosol and nucleus" in sp["B"][1]  # base: nucleus (the last state of that name), no note


def test_no_decision_stays_unspecified_with_a_note_listing_the_candidates():
    sp = run([st("other", "mitochondrion"), st("S", "cytosol"), st("S", "nucleus")], [("B", "S")])
    assert sp["B"][0] == "unspecified location" and "Placed in cytosol and nucleus" in sp["B"][1] and "nothing in the data decides" in sp["B"][1]


def test_the_steps_own_state_place_comes_first_as_the_drawing_reads_it():
    # no stated step state: the drawing uses the first state (n, nucleus); the sibling A (cytosol) must not outrank it
    sp = run([st("n", "nucleus"), st("c", "cytosol")], [("A", "c"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "nucleus" and "the place of the step's biological state" in sp["B"][1]


def test_same_name_states_at_one_place_are_unchanged():
    sp = run([st("S", "cytosol"), st("S", "cytosol")], [("A", "S"), ("B", "S")])
    assert sp["B"][0] == "cytosol" and "Placed in" not in sp["B"][1]


def test_two_differently_named_states_use_the_other_participants_place():
    sp = run([st("n", "nucleus"), st("c", "cytosol")], [("A", "n"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "nucleus" and sp["A"][0] == "nucleus"  # base: unspecified location
