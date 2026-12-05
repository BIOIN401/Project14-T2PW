"""VIS-41: an entity placed in several places (two states of one name, or two differently named states) is never sent to
"unspecified location" by a step that gives it no location of its own."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X


def st(name, sub):
    return {"name": name, "species": "Homo sapiens", "subcellular_location": sub}


def run(states, placements, rstate=None):
    p = {"biological_states": states,
         "entities": {"species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}], "compounds": [{"name": "A"}, {"name": "B"}], "proteins": []},
         "element_locations": {"compound_locations": [{"compound": c, "biological_state": s} for c, s in placements]},
         "processes": {"reactions": [dict({"name": "r", "inputs": ["A"], "outputs": ["B"]}, **({"biological_state": rstate} if rstate else {}))], "transports": [], "interactions": []}}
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


def test_rule_two_decides_when_the_steps_state_is_not_one_of_the_placements():
    sp = run([st("other", "mitochondrion"), st("n", "nucleus"), st("c", "cytosol")], [("A", "n"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "nucleus" and "the place of the other participants of this step" in sp["B"][1]


def test_a_step_names_its_state_in_another_case_and_rule_one_still_reads_it():
    # drawing reads state names case-insensitively; the sibling A (golgi) must not win over the step's own state (lysosome)
    sp = run([st("other", "mitochondrion"), st("lysosome state", "lysosome"), st("golgi state", "Golgi apparatus")],
             [("A", "golgi state"), ("B", "golgi state"), ("B", "lysosome state")], rstate="Lysosome State")
    assert sp["B"][0] == "lysosome" and "stated state Lysosome State" in sp["B"][1]


def test_a_stated_step_state_outside_the_placements_decides_and_the_note_lists_the_others():
    sp = run([st("other", "mitochondrion"), st("lyso", "lysosome"), st("n", "nucleus"), st("c", "cytosol")],
             [("A", "n"), ("B", "n"), ("B", "c")], rstate="LYSO")
    assert sp["B"][0] == "lysosome" and "stated state LYSO; the paper also places it in nucleus, cytosol" in sp["B"][1]


def test_a_default_state_outside_the_placements_falls_to_the_other_participants():
    sp = run([st("lyso", "lysosome"), st("n", "nucleus"), st("c", "cytosol")], [("A", "n"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "nucleus" and "other participants" in sp["B"][1]
