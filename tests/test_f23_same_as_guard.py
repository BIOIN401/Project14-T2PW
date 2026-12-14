"""F23: a SAME_AS union is applied only when the two names are one molecule.

Item 56 of the check9 run: the LLM inferred ``spermidine SAME_AS N1-acetylspermidine`` (a substrate and its product), the
normaliser folded the product into the substrate, and the acetylation step became a no-op and was dropped.
"""

from __future__ import annotations

import pytest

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
        reactions=[{"name": "R", "inputs": ["Ala", "ATP"], "outputs": ["ADP"]}],
    )
    # no reaction has the two names on opposite sides: nothing argues against it
    assert len(_names(canonicalize_same_as_aliases(payload))) == 1


def test_shared_chebi_id_merges_even_across_a_reaction():
    payload = _payload(
        [
            {"name": "vitamin B1", "mapped_ids": {"chebi": "CHEBI:18385"}},
            {"name": "thiamine", "chebi_id": "CHEBI:18385"},
        ],
        [("vitamin B1", "thiamine", "")],
    )
    assert len(_names(canonicalize_same_as_aliases(payload))) == 1


def test_unprovable_but_uncontradicted_synonym_is_still_merged():
    payload = _payload([{"name": "tetrahydrobiopterin"}, {"name": "BH4"}], [("tetrahydrobiopterin", "BH4", None)])
    assert len(_names(canonicalize_same_as_aliases(payload))) == 1


def test_a_name_that_is_the_other_plus_a_substituent_is_not_merged_even_without_a_reaction():
    payload = _payload(
        [{"name": "spermidine"}, {"name": "N1-acetylspermidine"}], [("spermidine", "N1-acetylspermidine", None)]
    )
    assert _names(canonicalize_same_as_aliases(payload)) == {"spermidine", "N1-acetylspermidine"}


@pytest.mark.parametrize(
    "a,b",
    [
        ("calcium", "calcium ion"),
        ("glutathione", "reduced glutathione"),
        ("phosphate", "inorganic phosphate"),
        ("glycerol 3-phosphate", "sn-glycerol 3-phosphate"),
        ("estradiol", "17\u03b2-estradiol"),
        ("diacylglycerol", "1,2-diacylglycerol"),
    ],
)
def test_ion_reduced_inorganic_sn_and_locant_variants_still_merge(a, b):
    assert len(_names(canonicalize_same_as_aliases(_payload([{"name": a}, {"name": b}], [(a, b, None)])))) == 1


@pytest.mark.parametrize(
    "a,b",
    [("L-DOPA", "dopamine"), ("(S)-reticuline", "(R)-reticuline"), ("L-alanine", "D-alanine"), ("NADH", "NADPH")],
)
def test_two_names_across_one_reaction_never_merge(a, b):
    payload = _payload(
        [{"name": a}, {"name": b}], [(a, b, None)], reactions=[{"name": "R", "inputs": [a], "outputs": [b]}]
    )
    out = canonicalize_same_as_aliases(payload)
    assert _names(out) == {a, b}
    assert out["processes"]["reactions"][0]["inputs"] == [a]
