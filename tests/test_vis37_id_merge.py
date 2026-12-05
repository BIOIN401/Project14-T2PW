"""VIS-37 phase 1b: compounds written under two names that carry the same primary id (ChEBI, KEGG, HMDB) are one drawn node."""
from __future__ import annotations

from t2pw.vision import diagram
from t2pw.vision.diagram import render as R
from t2pw.vision.drawing_model import from_payload


def payload(compounds, reactions=None):
    return {"entities": {"compounds": compounds, "proteins": [{"name": "EnzA"}],
                         "subcellular_locations": [{"name": "cytoplasm"}, {"name": "extracellular"}]},
            "biological_states": [{"name": "cyto", "subcellular_location": "cytoplasm"},
                                  {"name": "out", "subcellular_location": "extracellular"}],
            "processes": {"reactions": reactions or [{"name": "r", "inputs": ["serine"], "outputs": ["other"], "enzymes": ["EnzA"],
                                                      "biological_state": "cyto"}], "transports": [], "interactions": []}}


def names(dm):
    return [e["name"] for e in dm["entities"]["compounds"]]


def test_two_names_with_a_shared_id_are_one_node_with_the_other_name_in_its_note_and_the_report():
    p = payload([{"name": "L-serine", "chebi_id": "17115", "kegg_id": "C00065"}, {"name": "serine", "chebi_id": "CHEBI:17115"},
                 {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["L-serine", "other"]
    assert dm["processes"]["reactions"][0]["left"] == [{"entity_type": "compound", "entity_key": "cmp_1"}]  # "serine" resolves to the survivor
    assert "same compound as serine" in dm["entities"]["compounds"][0]["fold_note"] and "chebi 17115" in dm["entities"]["compounds"][0]["fold_note"]
    (m,) = rep["merged_by_id"]
    assert (m["kept"], m["merged"], m["shared_ids"]) == ("L-serine", "serine", {"chebi": "17115"})
    svg = diagram.render_svg(dm)
    assert "same compound as serine" in svg and diagram.selfcheck(dm, svg)["ok"]


def test_a_conflicting_primary_id_keeps_the_rows_apart_even_when_another_id_is_shared():
    # same ChEBI, but KEGG C01092 vs C00999: two molecules, never one node
    p = payload([{"name": "KAPA", "chebi_id": "1", "kegg_id": "C01092"}, {"name": "serine", "chebi_id": "1", "kegg_id": "C00999"}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["KAPA", "serine", "other"] and rep["merged_by_id"] == []


def test_rows_in_different_locations_never_share_a_node():
    p = payload([{"name": "L-serine", "chebi_id": "17115"}, {"name": "serine", "chebi_id": "17115"}, {"name": "other"}],
                [{"name": "r1", "inputs": ["L-serine"], "outputs": ["other"], "enzymes": ["EnzA"], "biological_state": "cyto"},
                 {"name": "r2", "inputs": ["serine"], "outputs": ["other"], "enzymes": ["EnzA"], "biological_state": "out"}])
    dm, _ = from_payload(p, "x")
    assert names(dm) == ["L-serine", "other"]  # one molecule ...
    m = R.build(dm)
    serine_nodes = [k for k in m.nodes if k[0] == "compound" and k[1] == "cmp_1"]
    assert len({k[2] for k in serine_nodes}) == 2  # ... drawn once per location, never one node across the two


def test_rows_without_ids_merge_only_through_a_synonym_link():
    # VIS-44 contract change: a row's own synonym list naming the other row now merges the pair (by synonym, not by id).
    p = payload([{"name": "serine"}, {"name": "L-serine", "synonyms": ["serine"]}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["serine", "other"] and rep["merged_by_id"] == [] and len(rep["merged_by_synonym"]) == 1
    # no synonym link and an id on one side only: still apart
    p = payload([{"name": "serine"}, {"name": "L-serine", "chebi_id": "17115"}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["serine", "L-serine", "other"] and rep["merged_by_synonym"] == []


def test_a_protein_with_the_same_uniprot_id_is_not_merged():
    p = payload([{"name": "serine"}, {"name": "other"}])
    p["entities"]["proteins"] = [{"name": "EntB", "uniprot_id": "P0ADI4"}, {"name": "holo-EntB", "uniprot_id": "P0ADI4"}]
    dm, rep = from_payload(p, "x")
    assert [e["name"] for e in dm["entities"]["proteins"]] == ["EntB", "holo-EntB"] and rep["merged_by_id"] == []
