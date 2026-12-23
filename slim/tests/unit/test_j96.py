"""Job 96: odd model replies, a dead model and a database outage. Literal inputs, a closed local port, a closed connection."""
import json
import socket
import sqlite3
from types import SimpleNamespace

import pytest

from t2pw_slim.llm.client import LLM, LLMError, read_answer, urllib_transport
from t2pw_slim.lookup import pathbank_db
from t2pw_slim.lookup.http import DOWN_HOSTS, DOWN_SECONDS, FetchError, Throttle, UrllibFetcher
from t2pw_slim.lookup.rhea import not_reached
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction
from t2pw_slim.out.report import MISSED, cause, llm_notes

from sample import settings


def answer(body, status=200):
    return read_answer(status, json.dumps(body))


def test_error_codes():
    a = answer({"error": {"code": "server_error", "message": "x"}})
    assert a.status == 502 and not a.refused  # asked again
    assert answer({"error": {"code": "429"}}).status == 429
    assert answer({"error": "boom"}).status == 400 and answer({"error": {"message": "no code"}}).status == 400


def test_error_on_the_choice_is_not_a_good_answer():
    part = {"message": {"content": '{"steps": [1'}, "finish_reason": "error"}
    a = answer({"choices": [{**part, "error": {"code": 429, "message": "slow down"}}]})
    assert a.status == 429 and a.content == ""


@pytest.mark.parametrize("body", [
    {"choices": "x"}, {"choices": {"a": 1}}, {"choices": 3}, {"choices": [None]}, {"choices": ["text"]},
    {"choices": [{"message": None}]}, {"choices": [{"message": "text"}]},
    {"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]}, {"choices": []}, [1, 2],
])
def test_odd_reply_shapes_are_an_empty_reply(body):
    a = answer(body)
    assert a.status == 200 and a.content == ""


def test_odd_usage_metadata_and_half_a_surrogate_pair():
    a = answer({"choices": [{"message": {"content": "a\ud800b"}}], "usage": "none"})
    assert a.usage is None and a.content == "a?b"
    for meta in ("text", ["provider_name"], 3):
        assert answer({"error": {"code": 500, "metadata": meta}}).status == 500


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_two_timeouts_in_a_row_end_the_model_calls(tmp_path):
    with socket.socket() as s:  # connections are taken and never answered
        s.bind(("127.0.0.1", 0))
        s.listen()
        url, tries = f"http://127.0.0.1:{s.getsockname()[1]}/", []
        send = lambda _u, h, b, _t: tries.append(1) or urllib_transport(url, h, b, 0.3)  # noqa: E731
        llm = LLM(settings(tmp_path), transport=send, sleep=lambda x: None)
        for _ in range(2):
            with pytest.raises(LLMError, match="twice in a row"):
                llm.ask_json("s", "u", "v")
    assert len(tries) == 2 and llm.refused and llm.failed_calls == 2


def test_a_host_is_skipped_when_its_time_is_spent():
    assert "www.rhea-db.org" in DOWN_HOSTS
    host = f"127.0.0.1:{closed_port()}"
    f = UrllibFetcher(Throttle(0), retries=0, down_hosts=frozenset({host}))
    for _ in range(3):  # failures alone never skip it
        with pytest.raises(FetchError, match="tries"):
            f.get_json(f"http://{host}/rhea")
    assert 0 < f.waited[host] < DOWN_SECONDS
    f.waited[host] = DOWN_SECONDS  # as after 15 minutes of waiting
    with pytest.raises(FetchError, match="tries"):
        f.get_json(f"http://{host}/rhea")
    with pytest.raises(FetchError, match="skipped for the rest of this run"):
        f.get_json(f"http://{host}/rhea")


def test_a_host_not_listed_is_never_skipped():
    f = UrllibFetcher(Throttle(0), retries=0)
    url = f"http://127.0.0.1:{closed_port()}/x"
    for _ in range(3):
        with pytest.raises(FetchError, match="tries"):
            f.get_json(url)


def test_the_outage_note_names_what_was_not_answered():
    pw = Pathway(name="p", organism="o")
    not_reached(pw, "step(s)", [], "")
    assert pw.notes == [] and not pw.run
    not_reached(pw, "step(s)", ["r1", "r4"], "down")
    assert [n.text for n in pw.notes] == ["Rhea gave no answer for 2 step(s): r1, r4. Last failure: down"]
    assert pw.run["databases"]["rhea"] == "not reached: down"


def test_dropped_pathbank_connection_keeps_the_stage_going():
    con = sqlite3.connect(":memory:")
    con.close()  # every query now raises, as on a connection the server dropped
    pw = Pathway(name="p", organism="o", compounds=[Compound(id="c1", name="pyruvate")])
    st = pathbank_db.fill(pw, SimpleNamespace(), query=lambda sql, params: con.execute(sql, params).fetchall())
    assert st == {"pathbank_db": "not reached: ProgrammingError"}
    assert [(c.name, c.about, c.verdict) for c in pw.checks] == [("pathbank_db", "c1", "unknown")]


def step(kind):
    return Reaction(id="r1", inputs=[Participant(ref="c1")], outputs=[Participant(ref="c2")], status="stated",
                    evidence=[Evidence(kind=kind)])


def test_a_run_with_a_failed_call_says_so_even_with_model_steps():
    pw = Pathway(name="p", organism="o", reactions=[step("paper")])
    llm_notes(pw, SimpleNamespace(last_error="OpenRouter answered HTTP 404", failed_calls=3))
    assert [n.text for n in pw.notes] == [f"{MISSED} 3. Last model error: OpenRouter answered HTTP 404"]
    pw = Pathway(name="p", organism="o", reactions=[step("paper")])
    llm_notes(pw, SimpleNamespace(last_error="", failed_calls=0))
    assert pw.notes == []
    assert cause(SimpleNamespace(last_error="x", refused="no credit")) == "" and cause(None) == ""
