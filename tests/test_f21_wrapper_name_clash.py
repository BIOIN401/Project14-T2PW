"""F21: a one-component complex that wraps its same-named protein is renamed "<name> complex", not left as a clash.

Real shape (check9 runs 54/56/57/58/59): PathBank's one-component complex "Chalcone synthase" next to the protein
"chalcone synthase" made strict quarantine drop the enzyme from every kept reaction, and the final strict gate
refuses a name that is both a protein and a protein_complex. A genuinely different pair (a paper-declared complex, a
real multi-protein complex sharing a protein's name) must still be flagged.
"""

from __future__ import annotations

import json
from copy import deepcopy

from t2pw.pipeline.strict_quarantine import quarantine_and_close

from test_strict_quarantine_contract_alignment import _base, _strict_failures

COMPONENT = {"name": "glutamate-cysteine ligase", "stoichiometry": 1}


def _clash(components=(COMPONENT,), *, pathbank=False):
    """_base() with reaction 0's wrapper renamed to its protein's name, holding ``components``."""
    payload = _base()
    wrapper = payload["entities"]["protein_complexes"][0]
    wrapper["name"] = "Glutamate-cysteine ligase"
    wrapper["components"] = [dict(c) for c in components]
    payload["processes"]["reactions"][0]["enzymes"][0]["entity"] = wrapper["name"]
    if pathbank:  # the check9 shape: not our generated wrapper but PathBank's one-component complex
        wrapper.pop("generated"), wrapper.pop("generation_reason")
        wrapper["pathbank_complex_id"] = 5362
    return payload


def _enzymes(result, index=0):
    return result.payload["processes"]["reactions"][index].get("enzymes")


def _flagged(result):
    return "ambiguous_entity_type:protein_complexes+proteins" in json.dumps(result.removed_entity_report)


def _kept_and_passes(payload):
    result = quarantine_and_close(payload, strict_db=True)
    assert result.refusal_reasons == []
    assert [e["entity"] for e in _enzymes(result)] == ["Glutamate-cysteine ligase complex"]
    names = [r["name"] for b in ("proteins", "protein_complexes") for r in result.payload["entities"][b]]
    assert names.count("Glutamate-cysteine ligase complex") == 1 and "Glutamate-cysteine ligase" not in names
    assert _strict_failures(result.payload) == []  # the next gate (process_normalizer + required fields) accepts it
    return result


def test_generated_wrapper_named_like_its_protein_keeps_the_enzyme():
    _kept_and_passes(_clash())


def test_pathbank_one_component_complex_keeps_the_enzyme():
    _kept_and_passes(_clash(pathbank=True))


def test_interaction_endpoint_follows_the_rename():
    payload = _clash(pathbank=True)
    payload["processes"]["interactions"] = [{
        "name": "glutathione inhibits ligase", "entity_1": "glutathione", "entity_2": "Glutamate-cysteine ligase",
        "relationship": "inhibition", "evidence": "feedback"}]
    result = quarantine_and_close(payload, strict_db=True)
    assert result.payload["processes"]["interactions"][0]["entity_2"] == "Glutamate-cysteine ligase complex"
    assert _strict_failures(result.payload) == []


def test_a_wrapper_missing_its_species_is_still_checked_and_does_not_refuse_the_run():
    payload = _clash(pathbank=True)
    payload["entities"]["protein_complexes"][0].pop("species")
    result = quarantine_and_close(payload, strict_db=True)
    assert result.refusal_reasons == []  # as on base: the enzyme leaves the reaction, the run stays
    assert not _enzymes(result)


def test_a_real_multi_protein_complex_sharing_the_name_is_still_ambiguous():
    result = quarantine_and_close(_clash([COMPONENT, {"name": "glutathione synthetase", "stoichiometry": 1}]), strict_db=True)
    assert not _enzymes(result) and _flagged(result)


def test_a_one_component_complex_wrapping_another_protein_is_still_ambiguous():
    result = quarantine_and_close(_clash([{"name": "glutathione synthetase", "stoichiometry": 1}]), strict_db=True)
    assert not _enzymes(result) and _flagged(result)


def test_a_complex_the_paper_declared_with_the_same_name_is_still_ambiguous():
    payload = _clash()
    payload["entities"]["protein_complexes"][0].pop("generated")
    result = quarantine_and_close(payload, strict_db=True)
    assert not _enzymes(result) and _flagged(result)


def test_different_uniprot_ids_are_not_one_entity():
    payload = _clash(pathbank=True)
    payload["entities"]["protein_complexes"][0]["components"][0]["uniprot"] = "P00001"
    result = quarantine_and_close(payload, strict_db=True)
    assert not _enzymes(result) and _flagged(result)


def test_malformed_rows_do_not_crash():
    payload = _clash(pathbank=True)
    payload["entities"]["protein_complexes"].append("not a row")
    payload["entities"]["proteins"].append({"name": ""})
    payload["entities"]["protein_complexes"].append({"components": [COMPONENT]})
    result = quarantine_and_close(deepcopy(payload), strict_db=True)
    assert "malformed_entity_row" in json.dumps(result.removed_entity_report)
