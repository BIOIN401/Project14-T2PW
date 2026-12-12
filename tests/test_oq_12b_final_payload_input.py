"""OQ-12b: the final payload gets the run's text on every path (app and ``run_pathway``), not only through ``run_pathway``.

The end-to-end proof is ``test_equivalence_default_path.py::test_the_app_and_run_pathway_agree`` (red before the fix: the
``final_payload_evidence.paper_text`` flag differed between the two arms). These are the cheap unit checks.
"""

from __future__ import annotations

import inspect

import pytest

from t2pw.service import extraction, final_payload as fpl


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "1")


def test_flag_on_records_the_text_and_its_source(flag_on):
    state: dict = {}
    fpl.record_run_text(state, "the run text")
    assert state == {"final_payload_paper_text": "the run text", "final_payload_paper_text_source": "run input text"}


def test_a_later_run_replaces_the_text_of_an_earlier_one(flag_on):
    state = {"final_payload_paper_text": "old paper"}  # the app's session state outlives a run
    fpl.record_run_text(state, "new paper")
    assert state["final_payload_paper_text"] == "new paper"


def test_flag_off_writes_nothing(monkeypatch):
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "0")
    state: dict = {}
    fpl.record_run_text(state, "the run text")
    assert state == {}


@pytest.mark.parametrize("bad", ["", "   \n", None, 5])
def test_empty_or_non_text_writes_nothing(flag_on, bad):
    state: dict = {}
    fpl.record_run_text(state, bad)
    assert state == {}


def test_a_state_that_cannot_be_written_is_left_alone(flag_on):
    fpl.record_run_text(object(), "text")  # no raise


def test_the_shared_extraction_step_calls_it_right_after_the_run_text_is_set():
    """Red without the fix: both the app and ``run_pathway`` run ``run_stage_two``; the hook lives there, once."""
    src = inspect.getsource(extraction.run_stage_two)
    assert 'state["pipeline_source_text"] = text' in src
    assert src.index("_fpl.record_run_text(state, text)") > src.index('state["pipeline_source_text"] = text')
