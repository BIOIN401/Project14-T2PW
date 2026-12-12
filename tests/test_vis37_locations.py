"""VIS-37 phase 1b: one location model (tissue > cell type > subcellular location) for the drawing and the SBML compartments."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.vision import diagram, locations as L
from t2pw.vision.drawing_model import from_payload

NS = {"s": X.SBML_NS, "t": X.T2PW_NS}


def state(name, tissue=None, cell_type=None, sub="cell"):
    return {k: v for k, v in {"name": name, "species": "Homo sapiens", "tissue": tissue, "cell_type": cell_type,
                              "subcellular_location": sub}.items() if v is not None}


def payload(states, transports=(), reactions=()):
    return {"biological_states": states,
            "entities": {"species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}],
                         "compounds": [{"name": "drug"}, {"name": "metab"}, {"name": "waste"}],
                         "proteins": [{"name": "EnzA"}]},
            "element_locations": {"compound_locations": []},
            "processes": {"reactions": list(reactions), "transports": list(transports), "interactions": []}}


def tissue_transports():
    return [{"name": "biliary excretion", "cargo": "drug", "from_biological_state": "liver state", "to_biological_state": "Bile"},
            {"name": "to the gut", "cargo": "drug", "from_biological_state": "liver state", "to_biological_state": "Gut lumen"}]


TISSUE_STATES = [state("liver state", tissue="liver"), state("Bile", tissue="bile"), state("Gut lumen", tissue="gut lumen")]


def sbml_root(p):
    return ET.fromstring(X.sbml_text(build_from_payload(p, {})).encode("utf-8"))


def compartment_of_species(root):
    comps = {c.get("id"): c.get("name") for c in root.iter("{%s}compartment" % X.SBML_NS)}
    return {s.get("id"): comps[s.get("compartment")] for s in root.iter("{%s}species" % X.SBML_NS)}, comps


# -- the spelling rule ---------------------------------------------------------------------------------------

def test_only_trivial_spelling_variants_are_one_term_and_each_merge_is_recorded():
    reg = L.Registry().scan({"biological_states": [
        state("a", cell_type="hepatocytes"), state("b", cell_type="hepatocyte"), state("c", cell_type="Kupffer cells"),
        state("d", cell_type="Kupffer cell"), state("e", cell_type="macrophage"), state("f", cell_type="macrophages"),
        state("g", cell_type="hepatic stellate cells"), state("h", cell_type="hepatic stellate cell"),
        state("i", tissue="taste buds"), state("j", tissue="taste bud")]})
    names = {x["kept"]: x["merged"] for x in reg.merges()}
    assert names == {"hepatocyte": ["hepatocytes"], "Kupffer cell": ["Kupffer cells"], "macrophage": ["macrophages"],
                     "hepatic stellate cell": ["hepatic stellate cells"], "taste bud": ["taste buds"]}
    a, b = reg.place(state("x", cell_type="Kupffer cell")), reg.place(state("y", cell_type="macrophage"))
    assert a.key != b.key and a.name == "Kupffer cell" and b.name == "macrophage"  # a subtype is not a spelling variant
    assert reg.place(state("x", cell_type="hepatocytes")).key == reg.place(state("y", cell_type="hepatocyte")).key


def test_the_drawing_merges_the_variants_lists_them_and_keeps_kupffer_and_macrophage_apart():
    states = [state("s1", cell_type="hepatocytes", sub="cytosol"), state("s2", cell_type="hepatocyte", sub="cytosol"),
              state("s3", cell_type="macrophage", sub="cytosol"), state("s4", cell_type="Kupffer cell", sub="cytosol"),
              state("s5", cell_type="macrophages", sub="cytosol")]
    rx = [{"name": "r%d" % i, "inputs": ["drug"], "outputs": ["metab"], "biological_state": s["name"]} for i, s in enumerate(states)]
    dm, rep = from_payload(payload(states, reactions=rx), "x")
    assert sorted(c["name"] for c in dm["cell_types"]) == ["Kupffer cell", "hepatocyte", "macrophage"]
    assert [s["cell_type_key"] for s in dm["biological_states"]][0] == [s["cell_type_key"] for s in dm["biological_states"]][1]
    assert {m["kept"] for m in rep["location_merges"]} == {"hepatocyte", "macrophage"} and dm["location_merges"] == rep["location_merges"]
    svg = diagram.render_svg(dm, style="cell")
    assert diagram.selfcheck(dm, svg)["ok"]


# -- a tissue under a generic subcellular location --------------------------------------------------------------

def test_a_generic_cell_under_a_tissue_does_not_hide_the_tissue_in_the_drawing():
    dm, _ = from_payload(payload(TISSUE_STATES, tissue_transports()), "x")
    names = {s["name"]: next(l["name"] for l in dm["subcellular_locations"] if l["key"] == s["subcellular_location_key"]) for s in dm["biological_states"]}
    assert names == {"liver state": "liver", "Bile": "bile", "Gut lumen": "gut lumen"}
    for t in dm["processes"]["transports"]:
        (el,) = t["transport_elements"]
        assert el["left_biological_state_key"] != el["right_biological_state_key"]
    svg = diagram.render_svg(dm)
    assert "same place on both sides" not in svg and "same as" not in svg
    assert diagram.selfcheck(dm, svg)["ok"]


def test_the_two_sides_of_a_tissue_transport_are_two_sbml_compartments():
    root = sbml_root(payload(TISSUE_STATES, tissue_transports()))
    sp, comps = compartment_of_species(root)
    assert {"liver", "bile", "gut lumen"} <= set(comps.values())
    for rx in root.iter("{%s}reaction" % X.SBML_NS):
        a = [sp[r.get("species")] for r in rx.findall("s:listOfReactants/s:speciesReference", NS)]
        b = [sp[r.get("species")] for r in rx.findall("s:listOfProducts/s:speciesReference", NS)]
        assert a == ["liver"] and b[0] in ("bile", "gut lumen")


def test_an_organelle_under_a_tissue_with_no_cell_type_is_still_the_organelle():
    reg = L.Registry()
    assert reg.place(state("x", tissue="liver", sub="cytosol")).key == reg.place(state("y", sub="cytosol")).key
    assert reg.place(state("x", tissue="liver")).level == "tissue" and reg.place(state("y")).level == "cell"


# -- cell types in SBML ----------------------------------------------------------------------------------------------

CT_STATES = [state("hep cytosol", tissue="liver", cell_type="hepatocytes", sub="cytosol"),
             state("hep2 cytosol", cell_type="hepatocyte", sub="cytosol"),
             state("mac cytosol", tissue="liver", cell_type="macrophage", sub="cytosol"),
             state("hsc cytosol", tissue="liver", cell_type="hepatic stellate cells", sub="cytoplasm")]


def test_no_cytosol_is_shared_by_two_cell_types_in_sbml():
    rx = [{"name": "r%d" % i, "inputs": ["drug"], "outputs": ["metab"], "biological_state": s["name"]} for i, s in enumerate(CT_STATES)]
    root = sbml_root(payload(CT_STATES, reactions=rx))
    sp, comps = compartment_of_species(root)
    drug_places = sorted(c for sid, c in sp.items() if sid.startswith("s_1_"))  # the first compound, one species per place
    # the 2 hepatocyte spellings are one; "hepatic stellate cells" is written only in the plural here, so that spelling is kept
    assert drug_places == ["cytoplasm (hepatic stellate cells)", "cytosol (hepatocyte)", "cytosol (macrophage)"]
    by_name = {c.get("name"): c for c in root.iter("{%s}compartment" % X.SBML_NS)}
    # OQ-50 rule 5: a cell type or a tissue nothing is in is no compartment, so there is no isPartOf to one; the nesting is in the note.
    # Was: an isPartOf "#m_c_hepatocyte" on the organelle and a hepatocyte compartment "#m_c_liver" under its tissue.
    assert "hepatocyte" not in by_name and "liver" not in by_name
    ann = ET.tostring(by_name["cytosol (hepatocyte)"], encoding="unicode")
    assert "isPartOf" not in ann and "Place: hepatocyte &gt; cytosol." in ann
    note = ET.tostring(by_name["cytosol (hepatocyte)"], encoding="unicode")
    assert "hepatocytes" in note and "singular / plural" in note  # the merge is visible in the SBML


def test_a_payload_without_tissue_or_cell_type_keeps_its_subcellular_compartments():
    p = payload([state("c", sub="cytoplasm"), state("e", sub="extracellular")],
                reactions=[{"name": "r", "inputs": ["drug"], "outputs": ["metab"], "biological_state": "c"}])
    _, comps = compartment_of_species(sbml_root(p))
    assert sorted(comps.values()) == ["cytoplasm"]  # OQ-50 rule 5: the extracellular state has nothing in it, so it is no compartment (was: both)
