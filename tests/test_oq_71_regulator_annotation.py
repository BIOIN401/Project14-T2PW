"""OQ-71: (1) the regulator of a transporter is in the SBML as a `t2pw:regulatedBy` annotation on the transporter's reference, not as a
modifier; (2) "allosteric activation" and its spellings are signed, as the drawing (`render.icls`) reads them. Hand-made payloads, XML read back."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.clean_model.vocab import classify
from t2pw.vision.diagram.render import icls

SB = "{%s}" % X.SBML_NS
TW = "{%s}" % X.T2PW_NS
NS = {"s": X.SBML_NS, "t": X.T2PW_NS}


def enz(name, role="catalyst"):
    return {"entity": name, "entity_type": "protein", "role": role, "provenance": "extracted", "evidence": "e"}


def payload(links, reactions=()):
    return {
        "biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"},
                              {"name": "peri", "species": "Escherichia coli", "subcellular_location": "periplasm"}],
        "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                     "subcellular_locations": [{"name": "cytoplasm"}, {"name": "periplasm"}],
                     "compounds": [{"name": n} for n in ("A", "B")],
                     "proteins": [{"name": n, "provenance": "extracted"} for n in ("Trans1", "Act1", "Inh1", "Enz1")],
                     "protein_complexes": [], "nucleic_acids": []},
        "processes": {"reactions": list(reactions),
                      "transports": [{"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri",
                                      "transporters": [enz("Trans1", "transporter")], "evidence": "q"}],
                      "interactions": links}}


def doc(p):
    return ET.fromstring(X.sbml_text(build_from_payload(p, {})).encode("utf-8"))


def transport_ref(root):
    t = next(r for r in root.iter(SB + "reaction") if r.get("name") == "A export")
    return t, next(t.iter(SB + "modifierSpeciesReference"))


def link(a, rel, b="Trans1", **kw):
    return {"entity_1": a, "entity_2": b, "relationship": rel, "evidence": "%s %s %s" % (a, rel, b), **kw}


# ---- 1. a regulator of a transporter -------------------------------------------------------------------------------------------

def test_a_regulator_of_a_transporter_is_written_on_the_transporter_reference_with_sign_and_provenance():
    root = doc(payload([link("Inh1", "inhibits", provenance="extracted"), link("Act1", "activates")]))
    t, m = transport_ref(root)
    assert m.get("sboTerm") == "SBO:0000019" and m.find("s:annotation/t:info/t:transporter", NS) is not None  # still the transporter, as OQ-70 wrote it
    got = {r.get("regulator"): r for r in m.iterfind("s:annotation/t:info/t:regulatedBy", NS)}
    assert set(got) == {"Inh1", "Act1"}
    assert (got["Inh1"].get("sign"), got["Inh1"].get("role"), got["Inh1"].get("kind"), got["Inh1"].get("interaction")) == ("negative", "inhibitor", "inhibition", "i_1")
    assert (got["Act1"].get("sign"), got["Act1"].get("role"), got["Act1"].get("interaction")) == ("positive", "activator", "i_2")
    assert got["Inh1"].get("label") == "paper"  # the link row and the transporter's role are both the paper's
    assert got["Act1"].get("label") == "unknown" and got["Act1"].get("linkLabel") == "unknown"  # a link with no provenance is never the paper's
    assert got["Inh1"].get("relationship") == "inhibits" and got["Inh1"].get("regulatorEntity")
    # not a modifier: the transport has the transporter only (the drawing draws the link entity to entity; SBGN has no arc on a transport)
    assert [x.get("sboTerm") for x in t.iter(SB + "modifierSpeciesReference")] == ["SBO:0000019"]


def test_the_interaction_annotation_says_where_the_regulator_of_a_transporter_was_written():
    root = doc(payload([link("Inh1", "inhibits")]))
    ix = next(root.iter(TW + "interaction"))
    assert ix.get("regulatesTransporterOn") == "t_1" and ix.get("modifierOn") is None
    assert "transporter of a transport" in ix.get("annotationOnlyBecause")  # still true of reactions; the old rule's text is unchanged


def test_a_link_with_no_sign_or_not_onto_a_transporter_adds_no_regulated_by():
    root = doc(payload([link("Act1", "binds"), link("Act1", "activates", b="Enz1")]))
    t, m = transport_ref(root)
    assert list(m.iterfind("s:annotation/t:info/t:regulatedBy", NS)) == []
    assert all(i.get("regulatesTransporterOn") is None for i in root.iter(TW + "interaction"))


def test_a_transporter_that_is_also_a_catalyst_gets_both_the_modifier_on_the_reaction_and_the_annotation_on_the_transport():
    rx = {"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "cyto", "evidence": "q", "enzymes": [enz("Trans1")]}
    root = doc(payload([link("Inh1", "inhibits")], [rx]))
    ix = next(root.iter(TW + "interaction"))
    assert ix.get("modifierOn") == "r_1" and ix.get("regulatesTransporterOn") == "t_1"
    r1 = next(r for r in root.iter(SB + "reaction") if r.get("name") == "r1")
    assert sorted(m.get("sboTerm") for m in r1.iter(SB + "modifierSpeciesReference")) == ["SBO:0000013", "SBO:0000020"]


def test_a_transport_with_a_regulated_transporter_still_validates():
    libsbml = pytest.importorskip("libsbml")
    d = libsbml.readSBMLFromString(X.sbml_text(build_from_payload(payload([link("Inh1", "inhibits")]), {})))
    d.checkConsistency()
    assert {d.getError(i).getErrorId() for i in range(d.getNumErrors())} <= {80501, 80601}


# ---- 2. allosteric spellings -----------------------------------------------------------------------------------------------------

ACTIVE = ["allosteric activation", "allosteric activator of", "allosteric activator", "allosteric activates", "allosterically activates",
          "Allosteric_Activation", "allosteric-activator-of"]
INHIBIT = ["allosteric inhibition", "allosteric inhibitor of", "allosteric inhibitor", "allosteric inhibits", "allosterically inhibits",
           "allosteric_inhibitor_of"]


@pytest.mark.parametrize("word", ACTIVE)
def test_an_allosteric_activation_is_an_activation_in_the_vocabulary_and_in_the_drawing(word):
    assert classify(word) == ("activation", "positive")
    assert icls(word) == "act"


@pytest.mark.parametrize("word", INHIBIT)
def test_an_allosteric_inhibition_is_an_inhibition_in_the_vocabulary_and_in_the_drawing(word):
    assert classify(word) == ("inhibition", "negative")
    assert icls(word) == "inh"


@pytest.mark.parametrize("word", ["regulates", "modulates", "affects", "allosteric regulation", "allosterically regulates", "allosteric modulator of"])
def test_no_sign_is_read_into_regulates_modulates_affects(word):
    assert classify(word)[1] == "unsigned"


def test_an_allosteric_activation_link_is_a_stimulator_modifier_in_the_sbml():
    rx = {"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "cyto", "evidence": "q", "enzymes": [enz("Enz1")]}
    p = payload([link("Act1", "allosteric activation", b="Enz1", provenance="extracted")], [rx])
    root = doc(p)
    r1 = next(r for r in root.iter(SB + "reaction") if r.get("name") == "r1")
    names = {s.get("id"): s.get("name") for s in root.iter(SB + "species")}
    assert sorted((names[m.get("species")], m.get("sboTerm")) for m in r1.iter(SB + "modifierSpeciesReference")) == [("Act1", "SBO:0000459"), ("Enz1", "SBO:0000013")]
    ix = next(root.iter(TW + "interaction"))
    assert (ix.get("kind"), ix.get("sign"), ix.get("modifierOn")) == ("activation", "positive", "r_1")
