"""OQ-F6: a view with no supported step is refused for every format, with a plain reason, on both quarantine routes.

The two payloads are real runs the saved strict runs failed on (`no_defensible_reaction_support`, stage_contracts.py:364-404):
PMC13474940 (the required-field gate refused, one step, no support) and PMC12071552 (the strict quarantine refused:
``minimum_core:no_surviving_process``; the non-strict output view still held two steps, none supported). Before F6 both gave a
drawing and an SBML with steps nobody stated.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT

D = Path(__file__).parent / "data" / "vision" / "generate"
NO_SUPPORT = ["pmc13474940_no_support_final_mapped.json", "pmc12071552_no_support_final_mapped.json"]
SUPPORTED = ["run39_final_mapped.json", "run56_final_mapped.json"]


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("T2PW_OFFLINE_CURATOR", "1")


def _big(name):
    return build_big_payload(json.loads((D / name).read_text(encoding="utf-8")))


@pytest.mark.parametrize("name", NO_SUPPORT)
@pytest.mark.parametrize("fmt", ["svg", "html", "sbml", "kgml", "sbgn", "pwml"])
def test_a_view_no_step_of_which_has_support_gives_no_file_and_says_why(name, fmt):
    with pytest.raises(G.GenerateError) as e:
        G.generate(_big(name), DEFAULT, fmt, offline=True)
    text = str(e.value)
    assert "No step of this pathway has support" in text or fmt in ("pwml", "kgml", "sbgn")  # pwml/kgml/sbgn may be refused earlier, by their own gate
    assert "Traceback" not in text and "/" not in text.replace("and/or", "")


@pytest.mark.parametrize("name", NO_SUPPORT)
@pytest.mark.parametrize("route", ["_kept", "_kept_pwml"])
def test_both_routes_refuse_an_unsupported_view(name, route):
    v = G.view(_big(name), DEFAULT)
    try:
        p = getattr(G, route)(v, {})
    except G.GenerateError as e:
        assert "No step of this pathway has support" in str(e) or "steps this file would keep have no support" in str(e) or "quarantine boundary refused" in str(e)
    else:
        pytest.fail("%s returned a payload whose steps have no support (%d steps)" % (route, len(p["processes"]["reactions"])))


@pytest.mark.parametrize("name", NO_SUPPORT)
def test_the_json_view_is_still_given(name):
    assert json.loads(G.generate(_big(name), DEFAULT, "json", offline=True))


@pytest.mark.parametrize("name", SUPPORTED)
def test_a_view_with_supported_steps_is_not_affected(name):
    big = _big(name)
    for fmt in ("svg", "sbml"):
        assert G.generate(big, DEFAULT, fmt, offline=True)


def test_a_content_error_of_the_required_field_gate_refuses_and_a_pwml_only_one_does_not(monkeypatch):
    big = _big(SUPPORTED[0])
    monkeypatch.setattr(G, "_KEPT", {})  # the kept payload is memoised by view hash; the second call must run the gate again
    real = G.validate_required_pwml_contract if hasattr(G, "validate_required_pwml_contract") else None
    from t2pw.pwml import ir

    def gate(code):
        return lambda payload, strict_db=True: {"ok": False, "errors": [{"code": code, "message": "x"}], "warnings": [], "summary": {}}

    monkeypatch.setattr(ir, "validate_required_pwml_contract", gate("protein_missing_external_identity"))  # PathWhiz identifier: PWML only
    assert G.generate(big, DEFAULT, "sbml", offline=True)
    G._KEPT.clear()
    monkeypatch.setattr(ir, "validate_required_pwml_contract", gate("reaction_missing_left_participants"))  # a step with an empty side: content
    with pytest.raises(G.GenerateError) as e:
        G.generate(big, DEFAULT, "sbml", offline=True)
    assert "reaction_missing_left_participants" in str(e.value) or "empty side" in str(e.value)
    del real
