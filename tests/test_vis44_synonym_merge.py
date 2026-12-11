"""VIS-44: a compound row whose own synonym list names another compound row is one drawn node, unless ChEBI, KEGG or HMDB conflict."""
from __future__ import annotations

from t2pw.vision import diagram
from t2pw.vision.diagram import render as R
from t2pw.vision.drawing_model import from_payload


def payload(compounds, reactions=None, proteins=None, complexes=None):
    ents = {"compounds": compounds, "proteins": proteins or [{"name": "EnzA"}],
            "subcellular_locations": [{"name": "cytoplasm"}, {"name": "extracellular"}]}
    if complexes:
        ents["protein_complexes"] = complexes
    return {"entities": ents,
            "biological_states": [{"name": "cyto", "subcellular_location": "cytoplasm"},
                                  {"name": "out", "subcellular_location": "extracellular"}],
            "processes": {"reactions": reactions or [{"name": "r", "inputs": ["other"], "outputs": ["other"], "enzymes": [],
                                                      "biological_state": "cyto"}], "transports": [], "interactions": []}}


def names(dm):
    return [e["name"] for e in dm["entities"]["compounds"]]


def test_the_menaquinone_shape_pathbank_id_differs_primary_ids_do_not_conflict_one_node_and_the_difference_is_named():
    p = payload([{"name": "DMK", "synonyms": ["demethylmenaquinone", "DMK"], "pathbank_compound_id": 41675},
                 {"name": "demethylmenaquinone", "pathbank_compound_id": 41547, "chebi_id": "48455"}, {"name": "other"}],
                [{"name": "r", "inputs": ["demethylmenaquinone"], "outputs": ["other"], "enzymes": ["EnzA"], "biological_state": "cyto"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["DMK", "other"]
    assert dm["processes"]["reactions"][0]["left"] == [{"entity_type": "compound", "entity_key": "cmp_1"}]  # the other name resolves to the survivor
    (m,) = rep["merged_by_synonym"]
    assert (m["kept"], m["merged"], m["listed_by"]) == ("DMK", "demethylmenaquinone", "DMK")
    assert m["id_differences"] == {"pathbank_compound_id": ["41675", "41547"]}  # recorded, not a conflict
    note = dm["entities"]["compounds"][0]["fold_note"]
    assert "same compound as demethylmenaquinone" in note and "pathbank_compound_id 41675 vs 41547" in note
    svg = diagram.render_svg(dm)
    assert "same compound as demethylmenaquinone" in svg and diagram.selfcheck(dm, svg)["ok"]


def test_a_synonym_pair_with_conflicting_primary_ids_stays_apart():
    p = payload([{"name": "MK", "synonyms": ["menaquinone"], "chebi_id": "6619", "kegg_id": "C11239"},
                 {"name": "menaquinone", "chebi_id": "16374", "kegg_id": "C00828"}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["MK", "menaquinone", "other"] and rep["merged_by_synonym"] == []
    p = payload([{"name": "MK", "synonyms": ["menaquinone"], "hmdb_id": "HMDB1"}, {"name": "menaquinone", "hmdb_id": "HMDB2"}, {"name": "other"}])
    assert names(from_payload(p, "x")[0]) == ["MK", "menaquinone", "other"]  # any one of the three types conflicts


def test_an_id_on_one_side_only_is_not_a_conflict_and_case_does_not_matter():
    p = payload([{"name": "DMK", "synonyms": ["  Demethylmenaquinone "]}, {"name": "demethylmenaquinone", "chebi_id": "48455"}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["DMK", "other"] and len(rep["merged_by_synonym"]) == 1


def test_a_listed_name_must_be_in_the_rows_own_synonyms_not_in_anothers_or_its_other_names():
    p = payload([{"name": "A"}, {"name": "B", "raw_name": "A", "short_name": "A", "common_name": "A"}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    # only the synonym list counts: B is still its own row and entity. OQ-50: B is shown by its raw_name "A" (was: its name "B")
    assert names(dm) == ["A", "A", "other"] and len(dm["entities"]["compounds"]) == 3 and rep["merged_by_synonym"] == []


def test_a_complex_and_a_protein_never_merge():
    p = payload([{"name": "other"}], proteins=[{"name": "EntB", "synonyms": ["EntB complex"]}],
                complexes=[{"name": "EntB complex", "synonyms": ["EntB"]}])
    dm, rep = from_payload(p, "x")
    assert [e["name"] for e in dm["entities"]["proteins"]] == ["EntB"] and [e["name"] for e in dm["entities"]["protein_complexes"]] == ["EntB complex"]
    assert rep["merged_by_synonym"] == []
    p = payload([{"name": "serine", "synonyms": ["EntB"]}, {"name": "other"}], proteins=[{"name": "EntB"}])  # a compound never takes a protein
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["serine", "other"] and [e["name"] for e in dm["entities"]["proteins"]] == ["EntB"] and rep["merged_by_synonym"] == []


def test_rows_in_different_locations_are_still_two_nodes():
    p = payload([{"name": "DMK", "synonyms": ["demethylmenaquinone"]}, {"name": "demethylmenaquinone"}, {"name": "other"}],
                [{"name": "r1", "inputs": ["DMK"], "outputs": ["other"], "enzymes": ["EnzA"], "biological_state": "cyto"},
                 {"name": "r2", "inputs": ["demethylmenaquinone"], "outputs": ["other"], "enzymes": ["EnzA"], "biological_state": "out"}])
    dm, _ = from_payload(p, "x")
    assert names(dm) == ["DMK", "other"]
    m = R.build(dm)
    nodes = [k for k in m.nodes if k[0] == "compound" and k[1] == "cmp_1"]
    assert len({k[2] for k in nodes}) == 2  # one molecule, drawn once per place, never one node across two


def test_a_name_only_a_third_row_lists_does_not_chain_the_rows():
    # X lists both names; A and B do not name each other. X pairs with the first (A); B stays apart.
    p = payload([{"name": "A"}, {"name": "B"}, {"name": "X", "synonyms": ["A", "B"]}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["A", "B", "other"] and [(m["kept"], m["merged"]) for m in rep["merged_by_synonym"]] == [("A", "X")]
    # a chain A -> B -> C (A lists B, B lists C): one pair only, the third row stays its own node
    p = payload([{"name": "A", "synonyms": ["B"]}, {"name": "B", "synonyms": ["C"]}, {"name": "C"}, {"name": "other"}])
    dm, rep = from_payload(p, "x")
    assert names(dm) == ["A", "C", "other"] and len(rep["merged_by_synonym"]) == 1
