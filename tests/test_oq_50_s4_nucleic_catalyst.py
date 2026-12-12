"""OQ-50 S4: a nucleic-acid catalyst (a ribozyme) is a catalyst in both outputs; the base SBML wrote its modifier, the first OQ-50 cut dropped it.

A compound named as a catalyst is still not drawn as one (the drawing says so in actors_not_proteins), so the SBML does not write one
either: the two outputs agree.
"""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload, _root, _species


def _p(kind):
    ents = {"nucleic_acids": [{"name": "RNase P RNA"}]} if kind == "nucleic" else {}
    return _payload(extra_entities=ents, compounds=("A", "B") + (("Mg",) if kind == "compound" else ()),
                    reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "RNase P RNA" if kind == "nucleic" else "Mg"}],
                                "biological_state": "cytosol"}])


def test_a_ribozyme_is_a_catalyst_in_the_drawing_and_a_modifier_in_the_sbml():
    p = _p("nucleic")
    assert [x["entity_type"] for x in _drawing(p)["processes"]["reactions"][0]["enzymes"]] == ["nucleic_acid"]
    root = _root(p)
    ids = {s.get("name"): s.get("id") for s in root.findall(".//{*}species")}
    assert [m.get("species") for m in root.findall(".//{*}modifierSpeciesReference")] == [ids["RNase P RNA"]]


def test_a_compound_named_as_a_catalyst_is_in_neither_output_as_one():
    p = _p("compound")
    assert _drawing(p)["processes"]["reactions"][0]["enzymes"] == []
    assert _root(p).findall(".//{*}modifierSpeciesReference") == []
    assert ("Mg", "cytosol") not in _species(_root(p))
