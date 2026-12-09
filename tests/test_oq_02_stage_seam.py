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
    assert fps.non_idempotent_stages(p) == ["<list>", "append"]  # the list differs, and the stage itself is named
    assert p == before  # the helper works on a copy
    monkeypatch.setattr(fps, "STAGES", [("set", setdefault)])
    assert fps.non_idempotent_stages(p) == []


def _run_seam(**kw):
    p = _payload()
    rep = fp.maybe_apply_final_id_fill(p, {"likely_organism": "Homo sapiens"}, {}, fetcher=_NoNet(), **kw)
    return p, rep


def test_empty_stages_leave_the_payload_byte_identical(monkeypatch) -> None:
    p_on, rep_on = _run_seam()
    # the baseline is computed with the hook truly absent: the module cannot be imported (sys.modules entry None, and the package
    # attribute hidden, because ``from package import submodule`` would otherwise find the attribute), so the hook's first import
    # raises and its whole body (snapshot, ctx build, stages) is skipped. Both patches are undone at the end of the test.
    import sys

    import t2pw.service as svc

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "t2pw.service.final_payload_stages", None)
        m.delattr(svc, "final_payload_stages")
        p_base, rep_base = _run_seam()
    assert rep_base.pop("output_stages").get("error", "").startswith(("ImportError", "ModuleNotFoundError"))  # the hook was absent
    assert sys.modules["t2pw.service.final_payload_stages"] is fps and svc.final_payload_stages is fps  # still importable afterwards
    assert json.dumps(p_on, sort_keys=True) == json.dumps(p_base, sort_keys=True)
    assert len(p_on["processes"]["reactions"]) == 1  # the merge really ran, so the comparison is not vacuous
    assert rep_on.pop("output_stages") == {}
    assert rep_on.keys() == rep_base.keys()
    monkeypatch.setenv("T2PW_OUTPUT_STAGES", "0")  # and the flag path: off returns {} and touches nothing
    p_off, _ = _run_seam()
    assert json.dumps(p_on, sort_keys=True) == json.dumps(p_off, sort_keys=True)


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
    assert ctx["offline"] is False  # the curator variable blocks only the real client; a chat_fn was injected (the gate's rule)
    assert ctx["fetcher"] is not None and set(ctx) >= {"cache", "fetcher", "today", "paper_text", "chat_fn", "offline"}


def test_a_raising_stage_in_the_hook_leaves_the_rest_of_the_report(monkeypatch) -> None:
    def boom(payload, ctx):
        payload["junk"] = 1
        raise RuntimeError("x")

    monkeypatch.setattr(fps, "STAGES", [("boom", boom)])
    p, rep = _run_seam()
    assert "junk" not in p and rep["output_stages"] == {"boom": {"error": "RuntimeError: x"}} and "evidence" in rep


# ---- review 1 -------------------------------------------------------------------------------------------------------------

def _tag(payload, ctx):  # idempotent alone: flags each unflagged row once
    for r in payload["rows"]:
        if not r.get("_f"):
            r["_f"] = True
            r.setdefault("marks", []).append("m")
    return {}


def _rebuild(payload, ctx):  # idempotent alone: rebuilds the rows without the private flag
    payload["rows"] = [{k: v for k, v in r.items() if k != "_f"} for r in payload["rows"]]
    return {}


def test_the_helper_checks_the_list_not_only_each_stage(monkeypatch) -> None:
    monkeypatch.setattr(fps, "STAGES", [("tag", _tag), ("rebuild", _rebuild)])
    p = {"rows": [{"id": 1}]}
    assert fps.non_idempotent_stages(p) == ["<list>"]  # each stage alone is fine, the list is not
    once = copy.deepcopy(p)
    fps.apply_output_stages(once)
    twice = copy.deepcopy(once)
    fps.apply_output_stages(twice)
    assert once != twice
    monkeypatch.setattr(fps, "STAGES", [("rebuild", _rebuild)])  # alone it is a fixed point
    assert fps.non_idempotent_stages(p) == []


def test_a_stage_raising_on_its_second_application_keeps_the_first_pass(monkeypatch) -> None:
    def once_only(payload, ctx):
        if payload.get("first"):
            payload["half"] = True
            raise RuntimeError("second time")
        payload["first"] = True
        return {}

    def see(payload, ctx):
        ctx["seen"].append(dict(payload))
        return {}

    monkeypatch.setattr(fps, "STAGES", [("once", once_only), ("see", see)])
    ctx = {"seen": []}
    assert fps.non_idempotent_stages({}, ctx) == []
    assert ctx["seen"] and all(s == {"first": True} for s in ctx["seen"])  # the next stage saw the first-pass result, never a reset


def test_the_hook_ctx_is_complete_and_none_means_default(monkeypatch) -> None:
    seen = {}
    monkeypatch.setattr(fps, "STAGES", [("p", lambda payload, ctx: seen.update(ctx) or {})])
    monkeypatch.delenv("T2PW_OFFLINE_CURATOR", raising=False)
    monkeypatch.delenv("T2PW_FINAL_PAYLOAD_BUDGET_S", raising=False)
    st = {"pathway_run_deadline": 1.0}
    fp.maybe_apply_final_id_fill(_payload(), {"likely_organism": "Homo sapiens"}, st, fetcher=_NoNet())
    assert {"fetcher", "cache", "today", "paper_text", "chat_fn", "offline", "state", "organism"} <= set(seen)
    assert seen["cache"] is None and seen["today"] is None and seen["chat_fn"] is None  # None = use the default (module docstring)
    assert seen["offline"] is False and seen["state"] is st and seen["organism"] == "Homo sapiens"
    assert "None means" in fps.__doc__ and "use the default" in fps.__doc__


_CHAT = lambda *a, **k: None  # noqa: E731  (an injected chat_fn; never called here)


@pytest.mark.parametrize("env,chat,expected", [
    ({"T2PW_FINAL_PAYLOAD_BUDGET_S": "0"}, None, True),
    ({"T2PW_FINAL_PAYLOAD_BUDGET_S": "0"}, _CHAT, True),     # budget 0 blocks every LLM call, injected or not
    ({"T2PW_OFFLINE_CURATOR": "1"}, None, True),             # the curator variable blocks the real client ...
    ({"T2PW_OFFLINE_CURATOR": "1"}, _CHAT, False),           # ... not an injected chat_fn (the gate's rule)
    ({"T2PW_FINAL_PAYLOAD_BUDGET_S": "5"}, None, False),
    ({}, None, False), ({}, _CHAT, False)])
def test_offline_follows_the_llm_gate_rule(monkeypatch, env, chat, expected) -> None:
    from t2pw.service.final_payload_compartments import _llm_gate

    seen = {}
    monkeypatch.setattr(fps, "STAGES", [("p", lambda payload, ctx: seen.update(ctx) or {})])
    monkeypatch.delenv("T2PW_OFFLINE_CURATOR", raising=False)
    monkeypatch.delenv("T2PW_FINAL_PAYLOAD_BUDGET_S", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    fp.maybe_apply_final_id_fill(_payload(), None, {}, chat_fn=chat, fetcher=_NoNet())
    assert seen["offline"] is expected and seen["organism"] == ""
    # the same answer as the gate for the two variables it reads (no deadline, no circuit in this test)
    assert (_llm_gate({}, chat, _NoNet()) in ("offline_switch", "offline_curator")) is expected


def test_a_resolver_that_mutates_then_raises_does_not_look_like_a_stage_change(monkeypatch) -> None:
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    calls = []

    def resolve(p):
        calls.append(1)
        p["processes"]["reactions"][0]["name"] = "RENAMED IN PLACE"  # commits a rename, then refuses (as compounds then species)
        raise PrefreezeResolutionError("c", "species refused")

    monkeypatch.setattr(fps, "STAGES", [("noop", lambda payload, ctx: {"changed": 0})])
    p = _payload()
    with pytest.raises(PrefreezeResolutionError):
        fp.prefreeze_with_final_fill(p, resolve, {"likely_organism": "Homo sapiens"}, {}, fetcher=_NoNet())
    assert len(calls) == 2  # the first call and the old full-restore retry; no third, stage-rollback call
    calls.clear()
    reports = []

    def resolve_then_ok(p):
        calls.append(1)
        if len(calls) == 1:
            p["processes"]["reactions"][0]["name"] = "RENAMED IN PLACE"
            raise PrefreezeResolutionError("c", "species refused")
        return {"ok": True}

    _res, rep = fp.prefreeze_with_final_fill(_payload(), resolve_then_ok, {"likely_organism": "Homo sapiens"}, {}, fetcher=_NoNet())
    reports.append(rep)
    assert len(calls) == 2 and not [k for k in rep if k.startswith("output_stages_")]


def test_prefreeze_rolls_back_only_the_stages_when_the_resolver_refuses_their_change(monkeypatch) -> None:
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    def bad_stage(payload, ctx):
        payload["processes"]["reactions"][0]["inputs"].append("DB ADDED")
        return {"added": 1}

    calls = []

    def resolve(p):
        calls.append(copy.deepcopy(p))
        if "DB ADDED" in p["processes"]["reactions"][0]["inputs"]:
            raise PrefreezeResolutionError("c", "refused")
        return {"ok": True}

    monkeypatch.setattr(fps, "STAGES", [("bad", bad_stage)])
    p = _payload()
    res, rep = fp.prefreeze_with_final_fill(p, resolve, {"likely_organism": "Homo sapiens"}, {}, fetcher=_NoNet())
    assert res == {"ok": True} and len(calls) == 2
    assert len(p["processes"]["reactions"]) == 1  # the merge (an earlier step) is kept
    assert "DB ADDED" not in p["processes"]["reactions"][0]["inputs"]  # the stage change is gone
    assert "PrefreezeResolutionError: c: refused" in rep["output_stages_rolled_back_after_resolver_error"]
    assert rep["output_stages"] == {"bad": {"added": 1}} and "restored_after_resolver_error" not in rep


def test_prefreeze_restores_everything_when_the_retry_also_fails(monkeypatch) -> None:
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    def stage(payload, ctx):
        payload["x"] = 1
        return {}

    n = []

    def resolve(p):
        n.append(1)
        if len(n) <= 2:
            raise PrefreezeResolutionError("c", "always")
        return {"ok": True}

    monkeypatch.setattr(fps, "STAGES", [("s", stage)])
    p = _payload()
    before = copy.deepcopy(p)
    res, rep = fp.prefreeze_with_final_fill(p, resolve, None, {}, fetcher=_NoNet())
    assert p == before and res == {"ok": True} and len(n) == 3
    assert "output_stages_rollback_retry_failed" in rep and "restored_after_resolver_error" in rep


def test_prefreeze_with_empty_stages_calls_the_resolver_exactly_as_before(monkeypatch) -> None:
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    n = []

    def resolve(p):
        n.append(1)
        if len(n) == 1:
            raise PrefreezeResolutionError("c", "fill caused it")
        return {"ok": True}

    p = _payload()
    before = copy.deepcopy(p)
    res, rep = fp.prefreeze_with_final_fill(p, resolve, None, {}, fetcher=_NoNet())
    assert p == before and len(n) == 2 and "restored_after_resolver_error" in rep  # the old path: full restore, one retry
    assert "output_stages_rolled_back_after_resolver_error" not in rep


def test_with_no_stage_the_prefreeze_seam_leaves_the_state_alone_when_the_resolver_refuses(monkeypatch) -> None:
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    def resolve(p):
        raise PrefreezeResolutionError("c", "always")

    state: dict = {}
    with pytest.raises(PrefreezeResolutionError):
        fp.prefreeze_with_final_fill(_payload(), resolve, {"likely_organism": "Homo sapiens"}, state, fetcher=_NoNet())
    assert state == {}  # OQ-02b publishes the report early only when a stage is registered
