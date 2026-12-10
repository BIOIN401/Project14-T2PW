"""OQ-02 reviews 1 and 2: the fill report (with ``output_stages``) reaches the run's state at the post-pipeline call site, is cleared
at the start of the next run, and reaches disk as ``final_payload_fill_report.json`` through the batch driver's
``_add_common_artifacts`` (the one function every engine uses) only when a stage ran or a rollback was recorded. Harness: the
one test_c052 uses (no browser, no DB, no LLM). Run this file alone in its own pytest process (streamlit stub)."""
from __future__ import annotations

import json
import sys
import types
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if "streamlit" not in sys.modules:  # the repository's stub convention (see test_c052_*); only if the real one is not loaded
    _st = MagicMock(name="streamlit")
    _st.columns.side_effect = lambda spec=1, **__: [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    _st.tabs.side_effect = lambda labels, **__: [MagicMock() for _ in labels]
    _st.form_submit_button.return_value = False
    _st.checkbox.return_value = False
    _st.session_state = MagicMock()
    _st.session_state.get.return_value = None
    _st.session_state.__contains__ = lambda _s, _k: False
    sys.modules["streamlit"] = _st

import test_streamlit_stage2_orchestration as orchestration  # noqa: E402
import t2pw.service.final_payload as fp  # noqa: E402
import t2pw.service.final_payload_stages as fps  # noqa: E402
from t2pw.batch import driver as D  # noqa: E402

FILL_REPORT = {"enabled": True, "written": 0, "output_stages": {"toy": {"error": "RuntimeError: boom"}}}
ARTIFACT = "final_payload_fill_report.json"


class _NoNet:
    def get_json(self, url, params=None):
        return None

    get_text = get_json


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr("t2pw.clean_model.fill.cache.Cache._path", lambda self, key: None)  # memory only
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "1")
    monkeypatch.delenv("T2PW_OUTPUT_STAGES", raising=False)
    monkeypatch.setattr(fps, "STAGES", [])


def _stub(monkeypatch, report):
    def fake(payload, resolve, pathway_context=None, state=None, **kw):
        return {"ok": True, "review_required": {}}, report  # the resolver itself is not under test (no DB)

    monkeypatch.setattr(fp, "prefreeze_with_final_fill", fake)


def _real_fill_offline(monkeypatch):
    """The real fill, stages and rollback, with a fetcher that answers nothing and a resolver that accepts."""
    real = fp.prefreeze_with_final_fill

    def wrapped(payload, resolve, pathway_context=None, state=None, **kw):
        return real(payload, lambda p: {"ok": True, "review_required": {}}, pathway_context, state, fetcher=_NoNet(), **kw)

    monkeypatch.setattr(fp, "prefreeze_with_final_fill", wrapped)


def _run(tmp_path, state):
    payload = {"entities": {"compounds": [], "proteins": [], "species": [], "subcellular_locations": []},
               "processes": {"reactions": [], "transports": [], "interactions": []}}
    function, _ = orchestration._orchestration_harness(tmp_path, stage2_result={"payload": deepcopy(payload), "report": {"summary": {}}})
    kwargs = dict(orchestration._invoke_kwargs(tmp_path))
    if state is not None:
        kwargs["state"] = state
    return function(payload, **kwargs)


def _artifacts(state, result=None):
    """What ``pathway._drive`` does after the post-pipeline step: ``at = SimpleNamespace(session_state=state)``."""
    out: dict = {}
    D._add_common_artifacts(types.SimpleNamespace(session_state=state), result or {}, out)
    return out


# ---- state at the call site ---------------------------------------------------------------------------------------------

def test_the_fill_report_lands_in_state_and_the_result_dict_gains_no_key(tmp_path, monkeypatch) -> None:
    _stub(monkeypatch, FILL_REPORT)
    state: dict = {}
    result = _run(tmp_path, state)
    assert state["final_payload_fill_report"] is FILL_REPORT
    assert not any("fill_report" in k for k in result)


def test_an_empty_report_writes_nothing(tmp_path, monkeypatch) -> None:
    _stub(monkeypatch, {})
    state: dict = {}
    _run(tmp_path, state)
    assert state == {}


def test_no_state_does_not_crash(tmp_path, monkeypatch) -> None:
    _stub(monkeypatch, FILL_REPORT)
    _run(tmp_path, None)


def test_the_previous_runs_report_is_cleared_when_a_run_does_not_set_it(tmp_path, monkeypatch) -> None:
    _stub(monkeypatch, {})  # a run that produces no report (flag off) ...
    state = {"final_payload_fill_report": dict(FILL_REPORT)}  # ... after a run that did
    _run(tmp_path, state)
    assert "final_payload_fill_report" not in state and ARTIFACT not in _artifacts(state)


# ---- the artifact, from the real fill with registered stages -------------------------------------------------------------

def test_a_registered_stage_report_reaches_the_artifact(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fps, "STAGES", [("toy", lambda payload, ctx: {"anchored": 3})])
    _real_fill_offline(monkeypatch)
    state: dict = {}
    _run(tmp_path, state)
    out = _artifacts(state)
    assert json.loads(out[ARTIFACT])["output_stages"] == {"toy": {"anchored": 3}}


def test_a_raising_stage_error_reaches_the_artifact(tmp_path, monkeypatch) -> None:
    def boom(payload, ctx):
        raise KeyError("deliberate")

    monkeypatch.setattr(fps, "STAGES", [("boom", boom)])
    _real_fill_offline(monkeypatch)
    state: dict = {}
    _run(tmp_path, state)
    assert json.loads(_artifacts(state)[ARTIFACT])["output_stages"] == {"boom": {"error": "KeyError: 'deliberate'"}}


def test_no_stage_means_no_artifact(tmp_path, monkeypatch) -> None:
    _real_fill_offline(monkeypatch)
    state: dict = {}
    _run(tmp_path, state)
    assert state["final_payload_fill_report"]["output_stages"] == {}  # the report is there ...
    assert ARTIFACT not in _artifacts(state)  # ... but a run with no stages gains no file


def test_stages_flag_off_means_no_artifact(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fps, "STAGES", [("toy", lambda payload, ctx: {"anchored": 3})])
    monkeypatch.setenv("T2PW_OUTPUT_STAGES", "0")
    _real_fill_offline(monkeypatch)
    state: dict = {}
    _run(tmp_path, state)
    assert ARTIFACT not in _artifacts(state)


def test_the_flag_off_run_after_a_stage_run_does_not_republish_the_old_report(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fps, "STAGES", [("toy", lambda payload, ctx: {"anchored": 3})])
    _real_fill_offline(monkeypatch)
    state: dict = {}
    _run(tmp_path, state)
    assert ARTIFACT in _artifacts(state)
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "0")  # the second run on the same state: the fill is off, the report is {}
    _run(tmp_path, state)
    assert ARTIFACT not in _artifacts(state)


# ---- the driver function itself -----------------------------------------------------------------------------------------

def test_the_artifact_is_written_only_for_a_stage_report_or_a_rollback_key() -> None:
    assert ARTIFACT not in _artifacts({"final_payload_fill_report": {"output_stages": {}, "written": 2}})
    assert ARTIFACT not in _artifacts({})
    assert ARTIFACT not in _artifacts({"final_payload_fill_report": "not a dict"})
    assert ARTIFACT in _artifacts({"final_payload_fill_report": {"output_stages": {"a": {}}}})
    assert ARTIFACT in _artifacts({"final_payload_fill_report": {"output_stages": {},
                                                                  "output_stages_rolled_back_after_resolver_error": "x"}})


def test_a_non_serialisable_stage_report_still_gives_valid_json_and_never_raises() -> None:
    class Odd:
        def __repr__(self):
            return "<odd>"

    report = {"output_stages": {"s": {"blob": b"abc", "set": {2, 1}, "path": Path("a/b"), "odd": Odd()}}}
    text = _artifacts({"final_payload_fill_report": report})[ARTIFACT]
    assert json.loads(text)["output_stages"]["s"]["blob"] == "<3 bytes omitted>"
    circular: dict = {}
    circular["me"] = circular  # json.dumps raises ValueError: the driver's own fallback keeps the artifact valid JSON
    text = _artifacts({"final_payload_fill_report": {"output_stages": {"s": circular}}})[ARTIFACT]
    assert json.loads(text)["_unserializable"] is True


# ---- OQ-02b: a resolver that refuses even after the full restore ------------------------------------------------------------

def _refusing_fill_offline(monkeypatch, calls):
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    real = fp.prefreeze_with_final_fill

    def refuse(p):
        calls.append(1)
        raise PrefreezeResolutionError("PREFREEZE_X", "refused")

    def wrapped(payload, resolve, pathway_context=None, state=None, **kw):
        return real(payload, refuse, pathway_context, state, fetcher=_NoNet(), **kw)

    monkeypatch.setattr(fp, "prefreeze_with_final_fill", wrapped)


def test_a_stage_that_ran_and_was_rolled_back_leaves_its_report_when_the_resolver_refuses_anyway(tmp_path, monkeypatch) -> None:
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    def stage(payload, ctx):
        payload["added_by_stage"] = True  # a payload change, so the stage rollback is tried
        return {"anchored": 1}

    calls: list = []
    monkeypatch.setattr(fps, "STAGES", [("toy", stage)])
    _refusing_fill_offline(monkeypatch, calls)
    state: dict = {}
    with pytest.raises(PrefreezeResolutionError, match="PREFREEZE_X: refused"):  # the same exception as without a stage
        _run(tmp_path, state)
    assert len(calls) == 3  # first call, the stage-rollback retry, the full-restore call
    report = json.loads(_artifacts(state)[ARTIFACT])
    assert report["output_stages"] == {"toy": {"anchored": 1}}
    assert "output_stages_rolled_back_after_resolver_error" in report and "output_stages_rollback_retry_failed" in report
    assert "restored_after_resolver_error" in report


def test_with_no_stage_a_refusing_resolver_changes_nothing_new(tmp_path, monkeypatch) -> None:
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    calls: list = []
    _refusing_fill_offline(monkeypatch, calls)
    state: dict = {}
    with pytest.raises(PrefreezeResolutionError, match="PREFREEZE_X: refused"):
        _run(tmp_path, state)
    assert len(calls) in (1, 2)  # as before: the fill-restore retry only when the fill changed the payload
    assert "final_payload_fill_report" not in state and ARTIFACT not in _artifacts(state)
