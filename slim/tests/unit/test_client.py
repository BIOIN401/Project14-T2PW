import json

import pytest

from t2pw_slim.llm.client import LLM, LLMError
from t2pw_slim.llm.json_fix import parse

from sample import settings


def ok(content, provider="P1"):
    return 200, {}, json.dumps({"choices": [{"message": {"content": content}}], "provider": provider, "model": "m"})


class Script:
    def __init__(self, answers):
        self.answers = list(answers)
        self.bodies = []

    def __call__(self, url, headers, body, timeout):
        self.bodies.append(json.loads(json.dumps(body)))
        return self.answers.pop(0)


def test_retries_5xx_then_answers(tmp_path):
    t = Script([(503, {}, ""), (429, {"Retry-After": "1"}, ""), ok('{"steps": [1]}')])
    llm = LLM(settings(tmp_path), transport=t, sleep=lambda s: None)
    rep = llm.ask_json("sys", "user", "v1", require="steps")
    assert rep.data == {"steps": [1]} and len(t.bodies) == 3


def test_empty_reply_ignores_provider_on_second_extra_try(tmp_path):
    t = Script([ok('{}', "Bad"), ok('', "Bad"), ok('{"steps": [2]}', "Good")])
    llm = LLM(settings(tmp_path), transport=t, sleep=lambda s: None)
    rep = llm.ask_json("sys", "user", "v1", require="steps")
    assert rep.data == {"steps": [2]}
    assert t.bodies[2]["provider"] == {"ignore": ["Bad"]}


def test_cache_means_no_second_call(tmp_path):
    t = Script([ok('{"steps": [3]}')])
    s = settings(tmp_path)
    LLM(s, transport=t, sleep=lambda s: None).ask_json("a", "b", "v1")
    rep = LLM(s, transport=t, sleep=lambda s: None).ask_json("a", "b", "v1")
    assert rep.cached and rep.data == {"steps": [3]}


def test_bad_key_and_4xx_raise(tmp_path):
    with pytest.raises(LLMError):
        LLM(settings(tmp_path, OPENROUTER_API_KEY="nope"), transport=Script([]), sleep=lambda s: None).ask_json("a", "b", "v")
    with pytest.raises(LLMError):
        LLM(settings(tmp_path), transport=Script([(401, {}, "no")]), sleep=lambda s: None).ask_json("a", "b", "v")


def test_json_fix_salvages():
    assert parse('```json\n{"a": 1,}\n```') == {"a": 1}
    got = parse('{"steps": [{"a": 1}, {"b": 2}, {"c": ')
    assert got["steps"][:2] == [{"a": 1}, {"b": 2}]
