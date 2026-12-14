"""F21: a complex that only wraps the same-named protein is one entity, not an ``ambiguous_entity_type``.

Real shape (check9 runs 54/56/57/58/59): the PathBank one-component complex "Ornithine decarboxylase" next to the
protein "ornithine decarboxylase" made strict quarantine drop the enzyme from every kept reaction. A genuinely
different pair (a real multi-protein complex sharing a protein's name) must still be flagged.
"""

from __future__ import annotations

import json

from t2pw.pipeline.strict_quarantine import quarantine_and_close

from test_strict_quarantine_contract_alignment import _base


def _clash(components):
    """_base() with reaction 0's wrapper renamed to its protein's name, holding ``components``."""
    payload = _base()
    wrapper = payload["entities"]["protein_complexes"][0]
    wrapper["name"] = "Glutamate-cysteine ligase"
    wrapper["components"] = components
    payload["processes"]["reactions"][0]["enzymes"][0]["entity"] = wrapper["name"]
    return payload


def _enzymes(result, index=0):
    return result.payload["processes"]["reactions"][index].get("enzymes")


def test_one_component_wrapper_named_like_its_protein_keeps_the_enzyme():
    result = quarantine_and_close(_clash([{"name": "glutamate-cysteine ligase", "stoichiometry": 1}]), strict_db=True)
    assert "ambiguous_entity_type" not in json.dumps(result.quarantine_report)
    assert result.refusal_reasons == []
    assert [e["entity"] for e in _enzymes(result)] == ["Glutamate-cysteine ligase"]


def test_a_real_multi_protein_complex_sharing_the_name_is_still_ambiguous():
    components = [{"name": "glutamate-cysteine ligase", "stoichiometry": 1}, {"name": "glutathione synthetase", "stoichiometry": 1}]
    result = quarantine_and_close(_clash(components), strict_db=True)
    assert not _enzymes(result)
    assert "ambiguous_entity_type:protein_complexes+proteins" in json.dumps(result.removed_entity_report)


def test_a_one_component_complex_wrapping_another_protein_is_still_ambiguous():
    result = quarantine_and_close(_clash([{"name": "glutathione synthetase", "stoichiometry": 1}]), strict_db=True)
    assert not _enzymes(result)


def test_a_pathbank_matched_one_component_complex_is_the_same_entity():
    payload = _clash([{"name": "glutamate-cysteine ligase", "stoichiometry": 1}])
    wrapper = payload["entities"]["protein_complexes"][0]
    wrapper.pop("generated"), wrapper.pop("generation_reason")
    wrapper["pathbank_complex_id"] = 5359  # the check9 shape: PathBank's one-component complex of the same name
    result = quarantine_and_close(payload, strict_db=True)
    assert [e["entity"] for e in _enzymes(result)] == ["Glutamate-cysteine ligase"]


def test_a_complex_the_paper_declared_with_the_same_name_is_still_ambiguous():
    payload = _clash([{"name": "glutamate-cysteine ligase", "stoichiometry": 1}])
    wrapper = payload["entities"]["protein_complexes"][0]
    wrapper.pop("generated"), wrapper.pop("generation_reason")
    assert not _enzymes(quarantine_and_close(payload, strict_db=True))
