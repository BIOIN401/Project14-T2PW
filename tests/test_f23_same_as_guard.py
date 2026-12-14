"""F23: a SAME_AS union is applied only when the two names are one molecule.

Item 56 of the check9 run: the LLM inferred ``spermidine SAME_AS N1-acetylspermidine`` (a substrate and its product), the
normaliser folded the product into the substrate, and the acetylation step became a no-op and was dropped.
"""

from __future__ import annotations

from t2pw.pipeline.process_normalizer import _new_report, canonicalize_same_as_aliases


def _payload(compounds, same_as, reactions=None):
    return {
        "entities": {
            "species": [{"name": "Homo sapiens"}],
            "compounds": compounds,
            "proteins": [],
            "protein_complexes": [],
            "subcellular_locations": [],
        },
        "processes": {
            "reactions": reactions or [],
            "transports": [],
            "interactions": [
                {"entity_1": a, "entity_2": b, "relationship": "SAME_AS", "evidence": ev} for a, b, ev in same_as
            ],
        },
    }


def _names(out):
    return {row["name"] for row in out["entities"]["compounds"]}


def test_substrate_and_acetylated_product_stay_two_compounds_and_the_step_survives():
    payload = _payload(
        [{"name": "spermidine"}, {"name": "N1-acetylspermidine"}],
        [("spermidine", "N1-acetylspermidine", "synthesized by spermidine/spermine-N1-acetyltransferase (SSAT)")],
        reactions=[
            {"name": "Polyamine acetylation", "inputs": ["spermidine"], "outputs": ["N1-acetylspermidine"]},
        ],
    )
    report = _new_report()
    out = canonicalize_same_as_aliases(payload, report=report)

    assert _names(out) == {"spermidine", "N1-acetylspermidine"}
    reaction = out["processes"]["reactions"][0]
    assert reaction["inputs"] == ["spermidine"] and reaction["outputs"] == ["N1-acetylspermidine"]
    assert not any(it["relationship"] == "SAME_AS" for it in out["processes"]["interactions"])
    assert any(a["type"] == "same_as_skipped_different_molecules" for a in report["actions"])


def test_abbreviation_still_merges():
    payload = _payload(
        [{"name": "alanine"}, {"name": "Ala"}],
        [("Ala", "alanine", "conversion to Ala")],
        reactions=[{"name": "R", "inputs": ["Ala"], "outputs": ["alanine"]}],
    )
    out = canonicalize_same_as_aliases(payload)
    assert len(_names(out)) == 1


def test_shared_chebi_id_merges_names_that_are_not_variants():
    payload = _payload(
        [
            {"name": "vitamin B1", "mapped_ids": {"chebi": "CHEBI:18385"}},
            {"name": "thiamine", "chebi_id": "CHEBI:18385"},
        ],
        [("vitamin B1", "thiamine", "")],
    )
    out = canonicalize_same_as_aliases(payload)
    assert len(_names(out)) == 1


def test_different_chebi_ids_without_variant_names_do_not_merge():
    payload = _payload(
        [{"name": "thiamine", "chebi_id": "CHEBI:18385"}, {"name": "thiamine diphosphate", "chebi_id": "CHEBI:9532"}],
        [("thiamine", "thiamine diphosphate", "")],
    )
    out = canonicalize_same_as_aliases(payload)
    assert len(_names(out)) == 2


def test_evidence_parenthetical_alias_merges():
    payload = _payload(
        [{"name": "menaquinone"}, {"name": "vitamin K2"}],
        [("menaquinone", "vitamin K2", "menaquinone (MK, vitamin K2) is made from DHNA")],
    )
    out = canonicalize_same_as_aliases(payload)
    assert len(_names(out)) == 1


def test_stereo_prefix_variant_merges():
    payload = _payload([{"name": "farnesol"}, {"name": "E,E-farnesol"}], [("farnesol", "E,E-farnesol", "")])
    assert len(_names(canonicalize_same_as_aliases(payload))) == 1


def test_unprovable_but_uncontradicted_synonym_is_still_merged():
    payload = _payload([{"name": "tetrahydrobiopterin"}, {"name": "BH4"}], [("tetrahydrobiopterin", "BH4", None)])
    assert len(_names(canonicalize_same_as_aliases(payload))) == 1


def test_a_name_that_is_the_other_plus_a_substituent_is_not_merged_even_without_a_reaction():
    payload = _payload(
        [{"name": "spermidine"}, {"name": "N1-acetylspermidine"}], [("spermidine", "N1-acetylspermidine", None)]
    )
    assert _names(canonicalize_same_as_aliases(payload)) == {"spermidine", "N1-acetylspermidine"}
