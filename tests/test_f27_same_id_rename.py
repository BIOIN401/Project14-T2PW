"""F27: two spellings of one molecule (same database id) merge instead of raising
AMBIGUOUS_RENAME_TARGET; different or missing ids still raise."""

from __future__ import annotations

from typing import Optional

import pytest

from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

from test_prefreeze_compound_resolution import (
    _StubNameIndex, _compound, _payload, _run,
)


def _two_spellings(chebi_a: Optional[str], chebi_b: Optional[str]):
    payload = _payload()
    payload["entities"]["compounds"][1] = _compound("aminoacetic acid", chebi_b)
    payload["entities"]["compounds"][0] = _compound("gly", chebi_a)
    payload["processes"]["reactions"][0]["inputs"][1] = "aminoacetic acid"
    payload["processes"]["reactions"][1]["inputs"][0] = "aminoacetic acid"
    payload["processes"]["interactions"][0]["right"] = "aminoacetic acid"
    index = _StubNameIndex({
        "15428": {"id": 78, "name": "Glycine", "matched_on": "chebi"},
        "99999": {"id": 78, "name": "Glycine", "matched_on": "chebi"},
    })
    return payload, index


def test_same_id_two_spellings_merge_and_references_follow() -> None:
    payload, index = _two_spellings("CHEBI:15428", "CHEBI:15428")
    summary = _run(payload, index)

    names = [row["name"] for row in payload["entities"]["compounds"]]
    assert names == ["Glycine"]
    assert summary["rename_sources_collapsed"][0]["sources"] == ["aminoacetic acid", "gly"]
    procs = payload["processes"]
    assert procs["reactions"][0]["inputs"] == ["Glycine", "Glycine"]
    assert procs["reactions"][1]["inputs"] == ["Glycine"]
    assert procs["interactions"][0]["right"] == "Glycine"
    assert procs["transports"][0]["transport_elements"][0]["element"] == "Glycine"


def test_different_id_still_raises() -> None:
    payload, index = _two_spellings("CHEBI:15428", "CHEBI:99999")
    with pytest.raises(PrefreezeResolutionError) as excinfo:
        _run(payload, index)
    assert excinfo.value.code == "AMBIGUOUS_RENAME_TARGET"


def test_missing_id_still_raises() -> None:
    from t2pw.pwml.prefreeze_resolution import _reject_ambiguous_renames

    rename = {"gly": "Glycine", "aminoacetic acid": "Glycine"}
    before, after = ["gly", "aminoacetic acid"], ["Glycine", "Glycine"]
    rows = [{"name": "gly", "chebi_id": "CHEBI:15428"}, {"name": "aminoacetic acid"}]
    resolved = [{"name": "Glycine", "chebi_id": "CHEBI:15428", "db_row": {"id": 78}},
                {"name": "Glycine"}]  # no id on the second row
    with pytest.raises(PrefreezeResolutionError) as excinfo:
        _reject_ambiguous_renames(rename, before, after, {}, {}, rows, resolved)
    assert excinfo.value.code == "AMBIGUOUS_RENAME_TARGET"
    resolved[1]["db_row"] = {"id": 78}  # same id on both -> accepted
    _reject_ambiguous_renames(rename, before, after, {}, {}, rows, resolved)
