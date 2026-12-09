"""OQ-10: a transporter row with no stated role is a transporter claim, not a catalyst."""

from __future__ import annotations

from pathlib import Path

from t2pw.mapping.map_ids import _reaction_actor_name_and_type
from test_pathbank_unknown_fallback import (
    _map,
    _payload,
    _transporter_payload,
    _unmapped_result,
)


def _transporter_row(mapped_payload: dict) -> dict:
    return mapped_payload["processes"]["transports"][0]["transporters"]


def test_helper_default_role_depends_on_context() -> None:
    row = {"protein": "BioY"}
    assert _reaction_actor_name_and_type(row)[2] == "catalyst"
    assert _reaction_actor_name_and_type(row, "transporter")[2] == "transporter"
    # A stated role always wins over the default.
    assert _reaction_actor_name_and_type({"protein": "BioY", "role": "pump"}, "transporter")[2] == "pump"


def test_transporter_without_role_is_kept(tmp_path: Path) -> None:
    payload = _transporter_payload()
    del payload["processes"]["transports"][0]["transporters"][0]["role"]
    result = _map(payload, tmp_path, protein_result=_unmapped_result())

    rows = _transporter_row(result["payload"])
    assert [r["entity"] for r in rows] == ["ABCG-116"]
    assert rows[0]["role"] == "transporter"
    assert result["report"]["summary"]["transporter_unknown_fallbacks"] == 1


def test_transporter_declaring_catalyst_is_still_refused(tmp_path: Path) -> None:
    payload = _transporter_payload()
    payload["processes"]["transports"][0]["transporters"][0]["role"] = "catalyst"
    result = _map(payload, tmp_path, protein_result=_unmapped_result())

    assert _transporter_row(result["payload"]) == []
    assert result["report"]["summary"]["transporter_unknown_fallbacks"] == 0
    # The refusal must be recorded, not a silent drop.
    claims = result["payload"]["quarantined_process_claims"]
    assert [c["reason"] for c in claims] == ["declared_role_is_not_a_transporter_claim"]
    assert claims[0]["json_pointer"] == "/processes/transports/0/transporters/0"


def test_reaction_enzyme_without_role_is_still_a_catalyst(tmp_path: Path) -> None:
    payload = _payload()
    del payload["processes"]["reactions"][0]["enzymes"][0]["role"]
    result = _map(payload, tmp_path, protein_result=_unmapped_result())

    enzyme = result["payload"]["processes"]["reactions"][0]["enzymes"][0]
    assert enzyme["entity_type"] == "protein_complex"
    assert enzyme["role"] == "catalyst"
    assert result["report"]["summary"]["reaction_enzyme_unknown_fallbacks"] == 1
