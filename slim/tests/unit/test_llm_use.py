"""Job 95: cost totals, which HTTP answers end a run's model calls, and what an unfinished run folder looks like.

Pure functions on literal inputs. The usage object and the 402 and 403 bodies are the examples of OpenRouter's public
documentation (usage accounting, errors, limits), since no saved reply body holds a usage object. The 401 body is the one
OpenRouter sent for a made-up key on 2026-12-22."""
import json

from t2pw_slim.llm.client import read_answer, refusal, retry_wait
from t2pw_slim.out.report import llm_use, unfinished, use_line

USAGE = {"completion_tokens": 2, "cost": 0.95, "prompt_tokens": 194, "total_tokens": 196}


def test_use_sums_live_calls_by_kind():
    use = llm_use([("extract", False, False, USAGE), ("agent", False, True, USAGE), ("agent", True, False, None)])
    assert (use["live_calls"], use["cached_calls"], use["cut_replies"]) == (2, 1, 1)
    assert (use["prompt_tokens"], use["completion_tokens"], use["cost_credits"]) == (388, 4, 1.9)
    assert use["by_kind"]["agent"]["cost_credits"] == 0.95 and use["by_kind"]["extract"]["live_calls"] == 1


def test_missing_fields_are_not_zero():
    use = llm_use([("extract", False, False, None), ("extract", False, False, {"prompt_tokens": 5})])
    assert use["cost_credits"] == "not reported" and use["prompt_tokens"] == 5
    assert use["prompt_tokens_missing_from_calls"] == 1
    assert "cost in credits not reported" in use_line(use) and "tokens in 5 (missing from 1 call(s))" in use_line(use)
    assert llm_use([("extract", True, False, None)])["cost_credits"] == 0  # no live call: nothing was used


def test_which_answers_end_the_model_calls():
    assert "does not cover this call" in refusal(402, {"limit_source": "openrouter_credits"})
    assert "refused the API key" in refusal(401, {})
    assert "spending limit" in refusal(403, {"limit_source": "openrouter_key_limit"})
    assert refusal(403, {"patterns": ["x"]}) == ""  # a guardrail on this one text: no limit_source
    assert refusal(403, {"error_type": "content_policy_violation"}) == ""
    assert refusal(401, {"provider_name": "x"}) == "" and refusal(402, {"provider_code": "y"}) == ""  # that provider's
    assert refusal(429, {}) == "" and refusal(500, {}) == ""


def test_read_answer():
    a = read_answer(200, json.dumps({"choices": [{"message": {"content": "{"}, "finish_reason": "length"}], "usage": USAGE}))
    assert (a.status, a.content, a.cut, a.usage) == (200, "{", True, USAGE)
    a = read_answer(401, '{"error":{"message":"User not found.","code":401}}')
    assert a.refused and not a.busy
    a = read_answer(402, json.dumps({"error": {"code": 402, "metadata": {
        "reason": "in_flight_budget_exhausted", "limit_source": "openrouter_in_flight_budget"}}}))
    assert a.busy and a.refused  # waited for first, refused if it does not clear
    a = read_answer(200, json.dumps({"error": {"code": 402, "message": "no credit"}}))  # an error body with a 200
    assert a.status == 402 and a.refused and not a.busy
    a = read_answer(200, json.dumps({"error": {"message": "odd"}}))
    assert a.status == 400 and not a.refused and "odd" in a.error


def test_busy_provider_replies_keep_no_body():
    body = json.dumps({"error": {"code": 429, "message": "account words", "metadata": {"error_type": "rate_limit_exceeded"}}})
    assert read_answer(429, body).error == "HTTP 429 (rate_limit_exceeded)"
    assert read_answer(200, body).error == "provider error 429 (rate_limit_exceeded)"
    assert read_answer(503, "account words").error == "HTTP 503"


def test_retry_after_is_bounded():
    assert retry_wait(2.5, "30") == 30 and retry_wait(2.5, "3600") == 60 and retry_wait(2.5, "inf") == 60
    assert retry_wait(2.5, None) == 2.5 and retry_wait(2.5, "Wed, 21 Oct") == 2.5 and retry_wait(2.5, "nan") == 2.5


def test_unfinished_run_folders(tmp_path):
    assert unfinished(tmp_path) == ""  # a run with no search loop
    (tmp_path / "agent.jsonl").write_text("", encoding="utf-8")
    assert unfinished(tmp_path) == "no finished run"
    (tmp_path / "summary.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    assert unfinished(tmp_path) == ""
    (tmp_path / "summary.json").write_text(json.dumps({"status": "incomplete"}), encoding="utf-8")
    assert unfinished(tmp_path) == "incomplete run"
    (tmp_path / "summary.json").write_text('{"status": "o', encoding="utf-8")  # cut while being written
    assert unfinished(tmp_path) == "no finished run"
