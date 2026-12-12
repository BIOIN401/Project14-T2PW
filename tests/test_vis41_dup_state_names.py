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


def test_same_name_states_at_two_places_the_default_state_decides():
    sp = run([st("cyt", "cytosol"), st("S", "cytosol"), st("S", "nucleus")], [("A", "cyt"), ("B", "S")])
    # OQ-50: B is in every place an "S" carries (cytosol and nucleus), A is in cytosol: the one place both are in is the step's place
    assert sp["B"][0] == "cytosol" and sp["A"][0] == "cytosol"  # was: cytosol, with a "Placed in cytosol and nucleus" species note


def test_no_decision_stays_unspecified_with_a_note_listing_the_candidates():
    sp = run([st("other", "mitochondrion"), st("S", "cytosol"), st("S", "nucleus")], [("B", "S")])
    # OQ-50: A is placed nowhere, so no place is shared; the one not-stated place has one name in both outputs
    assert sp["B"][0] == "location not stated" and "Location not stated for this species" in sp["B"][1]  # was: "unspecified location" + candidates note


def test_the_default_state_place_comes_before_a_sibling():
    # no stated step state: there is no "first state in the list" fallback any more. The one place both participants are in decides.
    sp = run([st("n", "nucleus"), st("c", "cytosol")], [("A", "c"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "cytosol" and sp["A"][0] == "cytosol"  # was: nucleus, the first state, with a note


def test_same_name_states_at_one_place_are_unchanged():
    sp = run([st("S", "cytosol"), st("S", "cytosol")], [("A", "S"), ("B", "S")])
    assert sp["B"][0] == "cytosol" and "Placed in" not in sp["B"][1]


def test_two_differently_named_states_use_the_default_states_place():
    sp = run([st("n", "nucleus"), st("c", "cytosol")], [("A", "n"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "nucleus" and sp["A"][0] == "nucleus"  # base: unspecified location


def test_rule_two_decides_when_the_steps_state_is_not_one_of_the_placements():
    sp = run([st("other", "mitochondrion"), st("n", "nucleus"), st("c", "cytosol")], [("A", "n"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "nucleus" and sp["A"][0] == "nucleus"  # the shared place; the basis text moved to the reaction's notes


SL = [st("other", "mitochondrion"), st("lysosome state", "lysosome"), st("golgi state", "Golgi apparatus")]
PL = [("A", "golgi state"), ("B", "golgi state"), ("B", "lysosome state")]  # A only in golgi, B in golgi and lysosome


def test_a_stated_state_is_read_once_as_the_drawing_reads_it_for_every_participant():
    # exact, another case, and the state's location name: the drawing puts both A and B in lysosome for all three
    for rs in ("lysosome state", "Lysosome State", "lysosome"):
        sp = run(SL, PL, rstate=rs)
        assert sp["A"][0] == "lysosome" and sp["B"][0] == "lysosome", rs


def test_a_stated_state_outside_the_placements_decides_for_every_participant():
    sp = run([st("other", "mitochondrion"), st("lyso", "lysosome"), st("n", "nucleus"), st("c", "cytosol")],
             [("A", "n"), ("B", "n"), ("B", "c")], rstate="LYSO")
    assert sp["A"][0] == "lysosome" and sp["B"][0] == "lysosome"


def test_a_stated_state_that_resolves_to_nothing_never_lets_the_siblings_decide():
    sp = run(SL, PL, rstate="no such state")
    # OQ-50: a state that resolves to nothing states no place, so the next rule applies: Golgi is the one place A and B are both in.
    # Was: "unspecified location" (the siblings may not decide); the shared-place rule now says it with its basis ("shared").
    assert sp["B"][0] == "Golgi apparatus" and sp["A"][0] == "Golgi apparatus"


def test_a_default_state_outside_the_placements_falls_to_the_other_participants():
    sp = run([st("lyso", "lysosome"), st("n", "nucleus"), st("c", "cytosol")], [("A", "n"), ("B", "n"), ("B", "c")])
    assert sp["B"][0] == "nucleus" and sp["A"][0] == "nucleus"
