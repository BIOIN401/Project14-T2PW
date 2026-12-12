"""OQ-50: the drawing and the SBML are two views of ONE model.

Every test builds the drawing model (vision.drawing_model.from_payload) and the SBML (clean_model + export.sbml) from the same
small payload and compares them: the same entities, the same places, the same names. Rule numbers are the brief's.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.service.final_payload_merge import resolve_states
from t2pw.service.final_payload_stages import STAGES
from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L

NS = {"s": X.SBML_NS, "t": X.T2PW_NS}
NOT_STATED = "location not stated"


def _payload(compounds=("A", "B"), states=None, reactions=None, transports=None, interactions=None, proteins=(), context=None,
             locations=("cytosol", "mitochondrion"), element_locations=None, extra_entities=None):
    states = states if states is not None else [
        {"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"},
        {"name": "mito", "species": "Homo sapiens", "subcellular_location": "mitochondrion"}]
    p = {
        "metadata": {"pathway_name": "Demo"},
        "entities": {
            "species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}],
            "subcellular_locations": [{"name": n} for n in locations],
            "compounds": [c if isinstance(c, dict) else {"name": c} for c in compounds],
            "proteins": [x if isinstance(x, dict) else {"name": x, "species": "Homo sapiens"} for x in proteins],
            "protein_complexes": [], "nucleic_acids": []},
        "biological_states": states,
        "element_locations": element_locations or {"compound_locations": [], "protein_locations": []},
        "processes": {"reactions": reactions or [], "transports": transports or [], "interactions": interactions or []}}
    if context is not None:
        p["pathway_context"] = context
    for k, v in (extra_entities or {}).items():
        p["entities"][k] = v
    return p


def _drawing(p):
    return D.from_payload(copy.deepcopy(p), "Demo")[0]


def _root(p):
    return ET.fromstring(X.sbml_text(build_from_payload(copy.deepcopy(p), {})).encode("utf-8"))


def _species(root):
    """(name, compartment name) of every SBML species."""
    comp = {c.get("id"): c.get("name") for c in root.findall("s:model/s:listOfCompartments/s:compartment", NS)}
    return sorted((s.get("name"), comp[s.get("compartment")]) for s in root.findall("s:model/s:listOfSpecies/s:species", NS))


def _compartments(root):
    return sorted(c.get("name") for c in root.findall("s:model/s:listOfCompartments/s:compartment", NS))


def _state_name(dm, key):
    return {s["key"]: s for s in dm["biological_states"]}[key]


def _drawn_places(dm):
    """The drawing's place of each reaction, by reaction name, as the SBML names it."""
    out = {}
    for r in dm["processes"]["reactions"]:
        st = _state_name(dm, r["biological_state_key"])
        out[r["name"]] = (st["place"] or NOT_STATED) if st["name"] != "__auto_state__" else NOT_STATED
    return out


def _sbml_places(root):
    """The compartment of each reaction's first reactant species, by reaction name (a reaction happens in one place)."""
    comp = {c.get("id"): c.get("name") for c in root.findall("s:model/s:listOfCompartments/s:compartment", NS)}
    sp = {s.get("id"): comp[s.get("compartment")] for s in root.findall("s:model/s:listOfSpecies/s:species", NS)}
    out = {}
    for r in root.findall("s:model/s:listOfReactions/s:reaction", NS):
        refs = r.findall("s:listOfReactants/s:speciesReference", NS)
        if refs:
            out[r.get("name")] = sp[refs[0].get("species")]
    return out


def _drawn_entities(dm):
    return sorted((e["name"], e["entity_type"] if "entity_type" in e else k) for k, rows in dm["entities"].items() for e in rows)


# ---- rule 1: one identity rule -------------------------------------------------------------------------------------------------
def _both_names(compounds):
    p = _payload(compounds=compounds, reactions=[{"name": "r", "inputs": [c["name"] for c in compounds[:-1]], "outputs": [compounds[-1]["name"]],
                                                  "biological_state": "cytosol"}])
    return sorted(e["name"] for e in _drawing(p)["entities"]["compounds"]), sorted(n for n, _ in _species(_root(p)))


def test_one_identity_rule_a_shared_id_or_an_exact_synonym_is_one_entity_in_both_outputs():
    drawn, sbml = _both_names([{"name": "Glucose", "kegg_id": "C00031"}, {"name": "D-glucose", "kegg_id": "C00031"}, {"name": "Z"}])
    assert drawn == sbml == ["Glucose", "Z"]  # the old exporter kept two species
    drawn, sbml = _both_names([{"name": "Biotin", "synonyms": ["vitamin H"]}, {"name": "vitamin H"}, {"name": "Z"}])
    assert drawn == sbml == ["Biotin", "Z"]


def test_one_identity_rule_is_not_loosened_conflicting_ids_stay_two_in_both_outputs():
    drawn, sbml = _both_names([{"name": "Glucose", "kegg_id": "C00031"}, {"name": "D-glucose", "kegg_id": "C99999"}, {"name": "Z"}])
    assert drawn == sbml == ["D-glucose", "Glucose", "Z"]


def test_the_sbml_does_not_fold_across_kinds():
    p = _payload(compounds=["Heme"], proteins=["Heme"],
                 reactions=[{"name": "r", "inputs": ["Heme"], "outputs": ["Heme"], "enzymes": [{"entity": "Heme"}], "biological_state": "cytosol"}])
    dm = _drawing(p)
    kinds = {k for k, rows in dm["entities"].items() if any(e["name"] == "Heme" for e in rows)}
    assert kinds == {"compounds", "proteins"}
    assert len([n for n, _ in _species(_root(p)) if n == "Heme"]) >= 2


# ---- rule 2: one display name --------------------------------------------------------------------------------------------------
def test_the_raw_name_is_the_display_name_in_both_outputs_and_the_database_name_is_kept_for_hover_and_annotation():
    p = _payload(compounds=[{"name": "alpha-D-glucose 6-phosphate", "raw_name": "Glc6P"}, "B"],
                 reactions=[{"name": "r", "inputs": ["Glc6P"], "outputs": ["B"], "biological_state": "cytosol"}])
    dm = _drawing(p)
    assert "Glc6P" in [e["name"] for e in dm["entities"]["compounds"]]
    root = _root(p)
    assert ("Glc6P", "cytosol") in _species(root)
    text = ET.tostring(root, encoding="unicode")
    assert "alpha-D-glucose 6-phosphate" in text  # the database name stays in the annotation


def test_a_gene_symbol_the_paper_uses_is_the_name_shown():
    p = _payload(proteins=[{"name": "Carboxylesterase 2", "raw_name": "CES2", "species": "Homo sapiens"}],
                 reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "CES2"}], "biological_state": "cytosol"}])
    assert "CES2" in [e["name"] for e in _drawing(p)["entities"]["proteins"]]
    assert ("CES2", "cytosol") in _species(_root(p))


# ---- rule 3: one place rule, with a basis --------------------------------------------------------------------------------------
def test_a_stated_place_is_used_by_both_and_carries_the_stated_basis():
    p = _payload(reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "mito"}])
    dm = _drawing(p)
    assert dm["processes"]["reactions"][0]["place_basis"] == L.STATED
    assert _drawn_places(dm)["r"] == _sbml_places(_root(p))["r"] == "mitochondrion"


def test_a_step_with_no_place_is_not_stated_never_the_first_state_in_the_list_and_both_name_it_the_same():
    p = _payload(reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"]}])
    dm = _drawing(p)
    assert dm["processes"]["reactions"][0]["place_basis"] == L.NOT_STATED
    assert _drawn_places(dm)["r"] == _sbml_places(_root(p))["r"] == NOT_STATED == L.NOT_STATED_NAME
    assert "unspecified" not in " ".join(_compartments(_root(p))).lower()


def test_a_shared_place_is_the_one_place_all_participants_are_known_in():
    el = {"compound_locations": [{"compound": "A", "biological_state": "mito"}, {"compound": "B", "biological_state": "mito"}],
          "protein_locations": []}
    p = _payload(element_locations=el, reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"]}])
    dm = _drawing(p)
    assert dm["processes"]["reactions"][0]["place_basis"] == L.SHARED
    assert _drawn_places(dm)["r"] == _sbml_places(_root(p))["r"] == "mitochondrion"


def test_the_pathway_default_is_used_when_nothing_else_places_the_step_in_either_payload_shape():
    for ctx in ({"default_biological_state": {"name": "mito", "evidence": "all in mitochondria"}},
                {"default_biological_state": "mito"}):
        p = _payload(context=ctx, reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"]}])
        dm = _drawing(p)
        assert dm["processes"]["reactions"][0]["place_basis"] == L.PATHWAY
        assert _drawn_places(dm)["r"] == _sbml_places(_root(p))["r"] == "mitochondrion"
    plain = _payload(reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"]}])
    assert _drawing(plain)["processes"]["reactions"][0]["place_basis"] == L.NOT_STATED


def test_a_transports_cargo_is_in_the_from_place_on_one_side_and_the_to_place_on_the_other():
    p = _payload(transports=[{"name": "A in", "cargo": "A", "from_biological_state": "cytosol", "to_biological_state": "mito"}])
    assert {("A", "cytosol"), ("A", "mitochondrion")} <= set(_species(_root(p)))
    half = _payload(transports=[{"name": "A in", "cargo": "A", "to_biological_state": "mito"}])  # the from side is not stated
    assert {("A", NOT_STATED), ("A", "mitochondrion")} <= set(_species(_root(half)))
    dm = _drawing(p)
    el = dm["processes"]["transports"][0]["transport_elements"][0]
    assert _state_name(dm, el["left_biological_state_key"])["place"] == "cytosol"
    assert _state_name(dm, el["right_biological_state_key"])["place"] == "mitochondrion"


def test_a_defaulted_cell_is_not_a_statement():
    flagged = {"name": "cell state", "species": "Homo sapiens", "subcellular_location": "cell", "subcellular_location_is_default": True}
    auto = {"name": "__auto_state__", "species": "Homo sapiens", "subcellular_location": "cell"}
    legacy = {"name": "x", "species": "Homo sapiens", "subcellular_location": "cell", "provenance_lineage": [{"stage": "audit_repair"}]}
    real = {"name": "cell state", "species": "Homo sapiens", "subcellular_location": "cell"}
    assert L.is_default_place(flagged) and L.is_default_place(auto) and L.is_default_place(legacy)
    assert not L.is_default_place(real)
    assert not L.is_default_place({"name": "AutoState_x", "species": "Homo sapiens", "subcellular_location": "cytosol"})  # never by name
    p = _payload(states=[flagged], locations=("cytosol",), reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "cell state"}])
    assert _drawing(p)["processes"]["reactions"][0]["place_basis"] == L.NOT_STATED
    assert _sbml_places(_root(p))["r"] == NOT_STATED


# ---- rule 4: resolve_states ----------------------------------------------------------------------------------------------------
def test_resolve_states_is_the_first_payload_stage():
    assert STAGES[0][0] == "resolve_states" and STAGES[0][1] is resolve_states


def _states_payload():
    p = _payload(
        states=[{"name": "Blood", "species": "Homo sapiens", "tissue": "Blood"},
                {"name": "blood state", "species": "Homo sapiens"},
                {"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"}],
        reactions=[{"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "blood state"},
                   {"name": "r2", "inputs": ["B"], "outputs": ["A"], "biological_state": "Blood"}])
    return p


def test_a_state_with_no_stated_fields_whose_name_matches_another_states_tissue_is_that_state():
    p = _states_payload()
    out = copy.deepcopy(p)
    rep = resolve_states(out, {})
    names = [s["name"] for s in out["biological_states"]]
    assert "blood state" not in names and "Blood" in names
    assert {r["biological_state"] for r in out["processes"]["reactions"]} == {"Blood"}  # every reference is rewritten
    assert rep["merged"]
    assert "blood state" in str(rep["merged"][0]) and "Blood" in str(rep["merged"][0])  # both names are reported
    dm = _drawing(out)
    assert len([s for s in dm["biological_states"] if s["place"] == "Blood" or s["name"] == "Blood"]) == 1


def test_a_state_lacking_a_cell_type_merges_only_when_exactly_one_state_with_the_species_and_location_has_one():
    one = _payload(
        states=[{"name": "mito hepatocyte", "species": "Homo sapiens", "cell_type": "hepatocyte", "subcellular_location": "mitochondrion"},
                {"name": "mito", "species": "Homo sapiens", "subcellular_location": "mitochondrion"}],
        extra_entities={"cell_types": [{"name": "hepatocyte"}]},
        reactions=[{"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "mito"}])
    out = copy.deepcopy(one)
    rep = resolve_states(out, {})
    assert [s["name"] for s in out["biological_states"]] == ["mito hepatocyte"]
    assert out["processes"]["reactions"][0]["biological_state"] == "mito hepatocyte"
    assert "inferred" in str(rep) .lower()  # labelled as an inferred merge
    two = copy.deepcopy(one)
    two["biological_states"].append({"name": "mito stellate", "species": "Homo sapiens", "cell_type": "stellate cell",
                                     "subcellular_location": "mitochondrion"})
    out2 = copy.deepcopy(two)
    rep2 = resolve_states(out2, {})
    assert len(out2["biological_states"]) == 3  # two candidates: nothing is guessed
    assert rep2["deferred"]


def test_a_marked_default_state_is_treated_like_a_placeholder_by_the_merge():
    from t2pw.service.final_payload_merge import is_placeholder
    assert is_placeholder({"name": "cell state", "subcellular_location": "cell", "subcellular_location_is_default": True})
    assert not is_placeholder({"name": "cell state", "subcellular_location": "cell", "subcellular_location_is_default": False,
                               "cell_type": "hepatocyte"})


def test_resolve_states_fails_open_on_a_payload_with_no_states():
    out = {"processes": {}}
    assert not resolve_states(out, {}).get("merged") and out == {"processes": {}}


# ---- rule 5: no empty places ---------------------------------------------------------------------------------------------------
def test_no_empty_compartment_in_the_sbml_and_no_empty_state_box_in_the_drawing_model():
    p = _payload(locations=("cytosol", "mitochondrion", "nucleus"),
                 states=[{"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"},
                         {"name": "mito", "species": "Homo sapiens", "subcellular_location": "mitochondrion"},
                         {"name": "nuc", "species": "Homo sapiens", "subcellular_location": "nucleus"}],
                 reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "cytosol"}])
    root = _root(p)
    assert _compartments(root) == ["cytosol"]  # nothing is in the mitochondrion or the nucleus
    used = {c for _, c in _species(root)}
    assert set(_compartments(root)) == used
    assert NOT_STATED not in _compartments(root)  # the not-stated place exists only when something is in it
    from t2pw.vision import diagram
    assert [s["name"] for s in _drawing(p)["biological_states"]] == ["cytosol", "mito", "nuc"]  # no not-stated state when every step has a place
    for style in ("bands", "cell", "spine"):
        svg = diagram.render_svg(_drawing(p), style=style)
        assert "cytosol" in svg and not any(w in svg for w in ("mitochondrion", "nucleus", NOT_STATED)), style  # no empty box


# ---- part A, B: the model and the two outputs agree ------------------------------------------------------------------------------
def test_one_node_per_entity_per_place_a_catalyst_that_is_also_an_interaction_endpoint_is_one_species():
    p = _payload(proteins=["ENZ", "P2"],
                 reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "ENZ"}], "biological_state": "cytosol"}],
                 interactions=[{"name": "ENZ binds P2", "left": "ENZ", "right": "P2", "type": "binds",
                                "left_biological_state": "cytosol", "right_biological_state": "cytosol"}])
    root = _root(p)
    enz = [(n, c) for n, c in _species(root) if n == "ENZ"]
    assert enz == [("ENZ", "cytosol")]
    modifiers = [m.get("species") for m in root.findall("s:model/s:listOfReactions/s:reaction/s:listOfModifiers/s:modifierSpeciesReference", NS)]
    ids = {s.get("name"): s.get("id") for s in root.findall("s:model/s:listOfSpecies/s:species", NS)}
    assert modifiers == [ids["ENZ"]]  # the modifier points at the one species
    dm = _drawing(p)
    assert [e["name"] for e in dm["entities"]["proteins"]].count("ENZ") == 1
    assert ("P2", NOT_STATED) in _species(root)  # the interaction's other end is drawn, so it has a species too; the link states no place for it (round 4, N1)
    ix = root.find("s:model/s:annotation/t:info/t:interactions/t:interaction", NS)
    assert ix.get("sourceSpecies") == ids["ENZ"] and ix.get("targetSpecies") == ids["P2"]  # the link ends on the one node


def test_the_drawing_model_and_the_sbml_have_the_same_entities_places_and_names():
    p = _payload(compounds=[{"name": "Alpha", "raw_name": "Alpha-X"}, "B", "C"], proteins=["ENZ"],
                 reactions=[{"name": "r1", "inputs": ["Alpha-X"], "outputs": ["B"], "enzymes": [{"entity": "ENZ"}], "biological_state": "cytosol"},
                            {"name": "r2", "inputs": ["B"], "outputs": ["C"], "biological_state": "mito"}],
                 transports=[{"name": "B in", "cargo": "B", "from_biological_state": "cytosol", "to_biological_state": "mito"}])
    dm, root = _drawing(p), _root(p)
    drawn_names = sorted(e["name"] for rows in dm["entities"].values() for e in rows)
    assert drawn_names == sorted({n for n, _ in _species(root)})
    assert _drawn_places(dm) == {k: v for k, v in _sbml_places(root).items() if k in ("r1", "r2")}


def test_a_link_with_no_state_ends_on_the_node_an_earlier_link_drew_one_node_per_place_in_both_outputs():
    p = _payload(proteins=["P1", "P2", "P3"], locations=("cytosol", "nucleus"),
                 states=[{"name": "nuc", "species": "Homo sapiens", "subcellular_location": "nucleus"},
                         {"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"}],
                 interactions=[{"name": "P1 binds P2", "left": "P1", "right": "P2", "type": "binds", "biological_state": "nuc"},
                               {"name": "P1 binds P3", "left": "P1", "right": "P3", "type": "binds"}])
    res = D.resolve_model(p)
    assert [i["right_place"].name for i in res.interactions] == ["nucleus", NOT_STATED]  # P3 is drawn nowhere else: no place is stated for it (round 4, N1)
    assert res.interactions[1]["right_place"].basis == L.NOT_STATED
    species = _species(_root(p))
    assert sorted(species) == [("P1", "nucleus"), ("P2", "nucleus"), ("P3", NOT_STATED)]
    assert sorted(e["name"] for e in _drawing(p)["entities"]["proteins"]) == ["P1", "P2", "P3"]


def test_the_check_reads_the_spellings_the_sbml_merged_as_one_place_and_still_fails_for_a_real_difference():
    from t2pw.vision import diagram
    from t2pw.vision.checks import output_checks as OC
    p = _payload(locations=("periplasmic leaflet of the inner membrane", "periplasmic leaflet of inner membrane"), compounds=("A", "B", "C"),
                 states=[{"name": "s1", "species": "Homo sapiens", "subcellular_location": "periplasmic leaflet of the inner membrane"},
                         {"name": "s2", "species": "Homo sapiens", "subcellular_location": "periplasmic leaflet of inner membrane"}],
                 reactions=[{"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "s1"},
                            {"name": "r2", "inputs": ["B"], "outputs": ["C"], "biological_state": "s2"}])
    sbml = X.sbml_text(build_from_payload(copy.deepcopy(p), {}))
    assert len(OC.sbml_facts(sbml)["compartments"]) == 1 and OC.sbml_facts(sbml)["aliases"]  # the SBML merged the two spellings
    dm = _drawing(p)
    geo = diagram.drawing_geometry(dm)
    errs = lambda s: [f for f in OC.drawing_vs_sbml(dm, p, geo, s) if f["severity"] == "error"]  # noqa: E731
    assert errs(sbml) == []
    moved = sbml.replace("<species ", "<species ", 1)
    assert errs(moved.replace('name="B"', 'name="Bee"', 1))  # a species the drawing does not have is still an error


def _added(name):
    """A compound row a database added to a step (D-OQ1): it carries db_added and states no place of its own."""
    return {"name": name, "db_added": {"source": "rhea", "accession": "RHEA:1", "chebi_id": "CHEBI:1", "chebi_name": name}}


def test_a_database_added_participant_gets_its_steps_place_in_the_sbml_as_in_the_drawing_and_never_a_made_up_one():
    cases = [({"biological_state": "mito"}, "mitochondrion", L.STATED), ({}, NOT_STATED, L.NOT_STATED)]
    for extra, want, basis in cases:
        p = _payload(compounds=["A", "B", _added("H+")], reactions=[dict({"name": "r", "inputs": ["A", "H+"], "outputs": ["B"]}, **extra)])
        dm, root = _drawing(p), _root(p)
        assert dm["processes"]["reactions"][0]["place_basis"] == basis
        assert sorted(e["name"] for e in dm["entities"]["compounds"]) == ["A", "B", "H+"]
        assert _drawn_places(dm)["r"] == want
        assert ("H+", want) in _species(root) and ("A", want) in _species(root)  # the added participant sits with its step, in the SBML
        assert not [s for s in _species(root) if "unspecified" in s[1].lower()]
