"""OQ-12b: a complex with no members and no known species keeps no PathBank placeholder species (Arabidopsis thaliana) in the final
payload, like PathBank's Unknown protein (D-W24 7c). Only when the row is flagged ``cross_species_placeholder`` and every species value
it holds is the placeholder's own; never a species the paper or a database gave."""

from __future__ import annotations

import copy

import pytest

from t2pw.service.final_payload_evidence import check_evidence

_PH = {"species": "Arabidopsis thaliana", "organism": "Arabidopsis thaliana", "species_id": 4, "pathbank_species_id": 4}


def _payload(**complex_fields):
    row = {"name": "voltage-gated Ca++ channel", "components": [{"name": "Unknown", "pathbank_protein_id": 9659}],
           "mapping_meta": {"cross_species_placeholder": True}, **complex_fields}
    return {"entities": {"proteins": [], "protein_complexes": [row], "compounds": []}, "processes": {"reactions": [], "transports": []}}


def _row(p):
    return p["entities"]["protein_complexes"][0]


def test_the_placeholder_species_is_taken_off_and_the_lookup_key_kept():
    p = _payload(**_PH)
    rep = check_evidence(p, "")
    row = _row(p)
    assert not any(k in row for k in ("species", "organism", "species_id", "pathbank_species_id", "taxonomy_id"))
    assert row["pathwhiz_lookup_species"]["name"] == "Arabidopsis thaliana" and row["pathwhiz_lookup_species"]["pathbank_species_id"] == 4
    assert "species_not_asserted" in row and row["components"][0]["name"] == "Unknown"  # the complex and its member stay
    assert rep["placeholder_species_removed"] == ["Arabidopsis thaliana"] and p["final_payload_evidence"]["placeholder_species_removed"]


@pytest.mark.parametrize("fields", [
    {"species": "Mus musculus", "organism": "Mus musculus", "species_id": 12},                       # a species the paper gave
    {**_PH, "species_ref": {"name": "Arabidopsis thaliana", "source": "explicit_entity_species"}},     # the paper says Arabidopsis
    {**_PH, "species_id": 12},                                                                       # mixed: not all the placeholder's
], ids=["real-species", "explicit-ref", "mixed"])
def test_a_real_species_is_never_touched(fields):
    p = _payload(**fields)
    before = copy.deepcopy(p)
    check_evidence(p, "")
    assert p == before


def test_an_unflagged_complex_is_never_touched():
    p = _payload(**_PH)
    _row(p)["mapping_meta"] = {}
    before = copy.deepcopy(p)
    check_evidence(p, "")
    assert p == before
