"""OQ-02 review 1, item 3a: the fill report (with ``output_stages``) reaches the run's state at the post-pipeline call site, and the
result dict and the payload are not touched by it. Harness: the one test_c052 uses (no browser, no DB, no LLM)."""
from __future__ import annotations

import sys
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

FILL_REPORT = {"enabled": True, "written": 0, "output_stages": {"toy": {"error": "RuntimeError: boom"}}}


def _stub(monkeypatch, report):
    def fake(payload, resolve, pathway_context=None, state=None, **kw):
        return {"ok": True, "review_required": {}}, report  # the resolver itself is not under test (no DB)

    monkeypatch.setattr(fp, "prefreeze_with_final_fill", fake)


def _run(tmp_path, state):
    payload = {"entities": {"compounds": [], "proteins": [], "species": [], "subcellular_locations": []},
               "processes": {"reactions": [], "transports": [], "interactions": []}}
    function, _ = orchestration._orchestration_harness(tmp_path, stage2_result={"payload": deepcopy(payload), "report": {"summary": {}}})
    kwargs = dict(orchestration._invoke_kwargs(tmp_path))
    if state is not None:
        kwargs["state"] = state
    return function(payload, **kwargs)


def test_the_fill_report_lands_in_state_and_the_result_dict_gains_no_key(tmp_path, monkeypatch) -> None:
    _stub(monkeypatch, FILL_REPORT)
    state: dict = {}
    result = _run(tmp_path, state)
    assert state["final_payload_fill_report"] is FILL_REPORT
    assert not any("fill_report" in k for k in result)


@pytest.mark.parametrize("report", [{}, None])
def test_an_empty_report_or_no_state_writes_nothing(tmp_path, monkeypatch, report) -> None:
    _stub(monkeypatch, report or {})
    state: dict = {}
    _run(tmp_path, state)
    assert state == {}
    _stub(monkeypatch, FILL_REPORT)
    _run(tmp_path, None)  # state=None: no crash
