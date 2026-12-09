"""OQ-02: the payload-stage seam (service/final_payload_stages.py) and its one hook in maybe_apply_final_id_fill."""
from __future__ import annotations

import copy
import json

import pytest

import t2pw.service.final_payload as fp
import t2pw.service.final_payload_stages as fps


class _NoNet:
    def get_json(self, url, params=None):
        return None

    get_text = get_json


def _payload():
    def rx(name):
        return {"name": name, "inputs": ["lanosterol"], "outputs": ["FF-MAS"], "enzymes": [], "evidence": "paper says " + name,
                "biological_state": "cytosolic state"}
    return {"biological_states": [{"name": "cytosolic state", "species": "Homo sapiens", "subcellular_location": "cytosol"}],
            "entities": {"species": [{"name": "Homo sapiens", "classification": "Eukaryote", "taxonomy_id": "9606"}],
                         "subcellular_locations": [{"name": "cytosol"}]},
            "processes": {"reactions": [rx("A"), rx("A copy")], "transports": [], "interactions": []},
            "element_locations": {"compound_locations": []}}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr("t2pw.clean_model.fill.cache.Cache._path", lambda self, key: None)  # memory only
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "1")
    monkeypatch.delenv("T2PW_OUTPUT_STAGES", raising=False)
    monkeypatch.setattr(fps, "STAGES", [])


def _mark(tag):
    def stage(payload, ctx):
        payload.setdefault("order", []).append(tag)
        return {"tag": tag}
    return stage


def test_stages_start_empty_in_the_shipped_module() -> None:
    import importlib
    assert importlib.reload(fps).STAGES == []


def test_order_is_kept_and_reports_are_keyed_by_name(monkeypatch) -> None:
    monkeypatch.setattr(fps, "STAGES", [("b", _mark("b")), ("a", _mark("a")), ("c", _mark("c"))])
    p: dict = {}
    reps = fps.apply_output_stages(p)
    assert p["order"] == ["b", "a", "c"] and list(reps) == ["b", "a", "c"] and reps["a"] == {"tag": "a"}


def test_a_raising_stage_restores_the_payload_and_the_next_stage_runs(monkeypatch) -> None:
    def boom(payload, ctx):
        payload["order"] = ["half done"]
        payload["extra"] = 1
        del payload["keep"]
        raise ValueError("nope")

    monkeypatch.setattr(fps, "STAGES", [("one", _mark("one")), ("boom", boom), ("two", _mark("two"))])
    p = {"keep": [1]}
    reps = fps.apply_output_stages(p)
    assert p == {"keep": [1], "order": ["one", "two"]}
    assert reps["boom"] == {"error": "ValueError: nope"} and reps["two"] == {"tag": "two"}


def test_ctx_is_passed_and_may_be_missing_keys(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(fps, "STAGES", [("s", lambda payload, ctx: seen.append(dict(ctx)) or {})])
    fps.apply_output_stages({}, {"today": "2026-12-08"})
    fps.apply_output_stages({})
    assert seen == [{"today": "2026-12-08"}, {}]


@pytest.mark.parametrize("value", ["0", "false", "No", "OFF"])
def test_the_flag_turns_it_off(monkeypatch, value) -> None:
    monkeypatch.setenv("T2PW_OUTPUT_STAGES", value)
    monkeypatch.setattr(fps, "STAGES", [("a", _mark("a"))])
    p: dict = {}
    assert fps.apply_output_stages(p) == {} and p == {}


@pytest.mark.parametrize("value", ["", "1", "on", "anything"])
def test_the_flag_is_on_unless_off_valued(monkeypatch, value) -> None:
    monkeypatch.setenv("T2PW_OUTPUT_STAGES", value)
    monkeypatch.setattr(fps, "STAGES", [("a", _mark("a"))])
    p: dict = {}
    assert list(fps.apply_output_stages(p)) == ["a"] and p == {"order": ["a"]}


def test_the_idempotence_helper_catches_a_non_idempotent_toy_stage(monkeypatch) -> None:
    def append(payload, ctx):  # not idempotent: every pass adds one
        payload.setdefault("n", []).append(1)
        return {}

    def setdefault(payload, ctx):  # idempotent
        payload["flag"] = True
        return {}

    monkeypatch.setattr(fps, "STAGES", [("set", setdefault), ("append", append)])
    p = {"x": 1}
    before = copy.deepcopy(p)
    assert fps.non_idempotent_stages(p) == ["append"]
    assert p == before  # the helper works on a copy
    monkeypatch.setattr(fps, "STAGES", [("set", setdefault)])
    assert fps.non_idempotent_stages(p) == []


def _run_seam(**kw):
    p = _payload()
    rep = fp.maybe_apply_final_id_fill(p, {"likely_organism": "Homo sapiens"}, {}, fetcher=_NoNet(), **kw)
    return p, rep


def test_empty_stages_leave_the_payload_byte_identical(monkeypatch) -> None:
    p_on, rep_on = _run_seam()
    monkeypatch.setenv("T2PW_OUTPUT_STAGES", "0")
    p_off, rep_off = _run_seam()
    assert json.dumps(p_on, sort_keys=True) == json.dumps(p_off, sort_keys=True)
    assert len(p_on["processes"]["reactions"]) == 1  # the merge really ran, so the comparison is not vacuous
    assert rep_on.pop("output_stages") == {} and rep_off.pop("output_stages") == {}
    assert rep_on.keys() == rep_off.keys()


def test_the_hook_runs_after_every_existing_step_and_builds_ctx(monkeypatch) -> None:
    seen = {}

    def stage(payload, ctx):
        seen["keys"] = sorted(payload)
        seen["ctx"] = ctx
        seen["reactions"] = len(payload["processes"]["reactions"])
        return {"ok": True}

    monkeypatch.setattr(fps, "STAGES", [("probe", stage)])
    monkeypatch.setenv("T2PW_OFFLINE_CURATOR", "1")
    chat = lambda *a, **k: None  # noqa: E731
    p = _payload()
    rep = fp.maybe_apply_final_id_fill(p, {"likely_organism": "Homo sapiens"}, {"final_payload_paper_text": "TEXT"},
                                       fetcher=_NoNet(), chat_fn=chat, today="2026-12-08")
    assert rep["output_stages"] == {"probe": {"ok": True}}
    assert seen["reactions"] == 1 and "final_payload_evidence" in seen["keys"]  # after merge and after the evidence checks
    ctx = seen["ctx"]
    assert ctx["paper_text"] == "TEXT" and ctx["chat_fn"] is chat and ctx["today"] == "2026-12-08"
    assert ctx["offline"] is True and ctx["fetcher"] is not None and set(ctx) >= {"cache", "fetcher", "today", "paper_text", "chat_fn", "offline"}


def test_a_raising_stage_in_the_hook_leaves_the_rest_of_the_report(monkeypatch) -> None:
    def boom(payload, ctx):
        payload["junk"] = 1
        raise RuntimeError("x")

    monkeypatch.setattr(fps, "STAGES", [("boom", boom)])
    p, rep = _run_seam()
    assert "junk" not in p and rep["output_stages"] == {"boom": {"error": "RuntimeError: x"}} and "evidence" in rep
