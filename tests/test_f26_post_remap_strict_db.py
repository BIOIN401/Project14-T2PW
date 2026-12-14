"""F26: validate_post_remap keeps a generated-wrapper component protein with no id/species when strict_db is off."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

from t2pw.pipeline.stage_contracts import StageContractError, validate_post_remap  # noqa: E402


def _payload() -> dict:
    return {
        "entities": {
            "proteins": [{"name": "UGT71B7"}],
            "protein_complexes": [
                {"name": "UGT71B7 complex", "generated": True, "components": [{"name": "UGT71B7"}]}
            ],
        },
        "processes": {"reactions": [], "transports": [], "interactions": []},
    }


def test_strict_db_true_still_refuses_idless_wrapper_component():
    with pytest.raises(StageContractError) as exc:
        validate_post_remap(_payload())
    assert "must include" in str(exc.value) or exc.value.report["errors"]


def test_strict_db_false_keeps_idless_wrapper_component():
    report = validate_post_remap(_payload(), strict_db=False)
    assert not report["errors"]


def test_strict_db_false_still_refuses_unresolved_component():
    p = _payload()
    p["entities"]["proteins"] = []
    with pytest.raises(StageContractError):
        validate_post_remap(p, strict_db=False)
