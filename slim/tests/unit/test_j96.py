"""Job 96: odd model replies, a dead model and a database outage. Literal inputs, a closed local port, a closed connection."""
import json
import socket
import sqlite3
from types import SimpleNamespace

import pytest

from t2pw_slim.llm.client import read_answer
from t2pw_slim.lookup import pathbank_db
from t2pw_slim.lookup.http import DOWN_HOSTS, FetchError, Throttle, UrllibFetcher
from t2pw_slim.lookup.rhea import DOWN_NOTE, not_reached
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction
from t2pw_slim.out.report import NOMODEL, cause, llm_notes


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
    assert answer({"choices": [part]}).status == 502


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


def test_a_dead_host_is_asked_twice_then_skipped():
    assert "www.rhea-db.org" in DOWN_HOSTS
    host = f"127.0.0.1:{closed_port()}"
    f = UrllibFetcher(Throttle(0), retries=0, down_hosts=frozenset({host}))
    said = []
    for _ in range(3):
        with pytest.raises(FetchError) as e:
            f.get_json(f"http://{host}/rhea")
        said.append(str(e.value))
        assert e.value.status == -1
    assert "tries" in said[0] and "tries" in said[1] and "skipped for the rest of this run" in said[2]


def test_a_host_not_listed_is_never_skipped():
    f = UrllibFetcher(Throttle(0), retries=0)
    url = f"http://127.0.0.1:{closed_port()}/x"
    for _ in range(3):
        with pytest.raises(FetchError, match="tries"):
            f.get_json(url)


def test_the_outage_is_noted_once():
    pw = Pathway(name="p", organism="o")
    not_reached(pw, FetchError("first"))
    not_reached(pw, FetchError("second"))
    assert [n.text for n in pw.notes] == [f"{DOWN_NOTE}. First failure: first"]
    assert pw.run["databases"]["rhea"] == "not reached: second"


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


def test_a_run_with_a_failed_call_and_no_model_step_says_so():
    dead = SimpleNamespace(last_error="OpenRouter answered HTTP 404")
    pw = Pathway(name="p", organism="o", reactions=[step("db")])
    llm_notes(pw, dead)
    assert [n.text for n in pw.notes] == [f"{NOMODEL} Last model error: OpenRouter answered HTTP 404"]
    for kw, llm in (({"reactions": [step("paper")]}, dead), ({"reactions": [step("db")]}, SimpleNamespace(last_error=""))):
        pw = Pathway(name="p", organism="o", **kw)
        llm_notes(pw, llm)
        assert pw.notes == []
    pw = Pathway(name="p", organism="o", reactions=[step("db")])
    pw.run["agent"] = {"steps_proposed": 2}
    llm_notes(pw, dead)
    assert pw.notes == []
    assert cause(SimpleNamespace(last_error="x", refused="no credit")) == "" and cause(None) == ""
