"""OQ-50 B2: a one-protein wrapper complex and its protein are one node and one species in a place.

enterobactin EntB / EntC, ent-item6 EntB and urea CPS1 were drawn twice with the same label in one place: once as the step's complex
("isochorismatase", one component EntB) and once as the protein an interaction names. Identity still never crosses kinds by NAME
(Heme compound vs protein): the fold is by the complex's one component, never over conflicting UniProt ids.
"""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload, _root, _species


def _p(wrapper_uniprot="P0ADI4"):
    return _payload(
        proteins=[{"name": "EntB", "species": "Homo sapiens", "uniprot": "P0ADI4"}, "P2"],
        extra_entities={"protein_complexes": [{"name": "isochorismatase", "components": [
            {"name": "EntB", "stoichiometry": 1, "uniprot": wrapper_uniprot}]}]},
        reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "isochorismatase"}], "biological_state": "cytosol"}],
        interactions=[{"name": "P2 inhibits EntB", "left": "P2", "right": "EntB", "type": "inhibition", "biological_state": "cytosol"}])


def _count(dm, name):
    return sum(1 for rows in dm["entities"].values() for e in rows if e["name"] == name)


def test_the_wrapper_and_its_protein_are_one_node_and_one_species():
    p = _p()
    dm = _drawing(p)
    assert _count(dm, "EntB") == 1 and _count(dm, "isochorismatase") == 0
    assert [n for n, c in _species(_root(p)) if n == "EntB"] == ["EntB"]
    assert dm["processes"]["reactions"][0]["enzymes"] == [{"entity_type": "protein", "entity_key": dm["processes"]["interactions"][0]["right"]["entity_key"]}]


def test_the_catalyst_and_the_inhibition_end_are_one_modifier_species():
    root = _root(_p())
    ids = {s.get("name"): s.get("id") for s in root.findall(".//{*}species")}
    mods = [m.get("species") for m in root.findall(".//{*}modifierSpeciesReference")]
    assert mods == [ids["EntB"]]


def test_conflicting_uniprot_ids_keep_them_apart():
    dm = _drawing(_p("Q99999"))
    assert _count(dm, "EntB") == 2
