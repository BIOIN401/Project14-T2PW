# Job 95: a paid run that is measured and fails cleanly

Branch slim/fetch-j95, worktree C:/t/slimfetch/wt83, fdbd9553 on 53459393, then the review: e57e5406 (merge of slim/loop
3292c3dd), 7ea100d0 (code), 891a7d25 (script copies). Not pushed, not merged. No model call with a real key. .env not opened.
The merge commit has git's default message, without the attribution line: amending it was denied by the permission system.

## Review conditions (j95rev/VERDICT.md)
1. search.find_papers catches LLMError around judge. Replays of C:/t/fast/ck72/set32/runs, no key, HTTP cache only,
   by name (rp_before.log, rp_after.log): s_pterin failed with 0 papers, now 3 papers kept (it then stops at extract,
   which has no cached reply); s_shikimate failed with 0 steps, now 7 steps and a drawing. In refused mode
   (rp_ref.log) both are incomplete: pterin 3 papers, shikimate 7 steps.
2. A reply naming a provider never ends the run; a 403 ends it only with limit_source.
3. 429 and 5xx keep status and error_type only, also inside a 200 error body.
4. 402 words: "OpenRouter says the credit does not cover this call (HTTP 402)".
5. rhea.choose catches LLMError, notes it on the step and returns None; later steps get their turn. Not replayed.
- Retry-After: waited for at most 60 s (`retry_wait`).
- Scripts, in C:/t/fast and the repo copies: row.sh reruns a row whose summary.json is incomplete and exits 255 after
  one, so xargs starts no new row (par.sh and par2.sh unchanged). pbscore.py and fastscore.py list such a run apart,
  outside the totals and the baseline diff. Checked on made-up folders (scoretest/) and a copy of row.sh that can reach
  no interpreter (row_dry.sh): skip, rerun then stop, third row not started. Two batches side by side each stop on
  their own first refusal.
- The sections below describe fdbd9553; where they differ (403 rule, 402 words, the name-only limit), this list holds.

## What a run now reports
summary.json `llm.use` (also pathway.json `run.llm_use`): live_calls, cached_calls, cut_replies, prompt_tokens,
completion_tokens, cost_credits, and the same under `by_kind` (prompt version up to the first colon).
- "not reported" when no live reply gave the field. When only some did, the sum is kept as a floor and
  `<field>_missing_from_calls` says how many did not. No live call gives 0, which is true.
- live_calls counts replies received. A refused request and a timed out or 5xx attempt are not counted. OpenRouter
  may bill a timed out attempt; the client cannot see that.
- Console: `model calls: N live, N cached, N cut; tokens in N, out N; cost in credits X`.
- Fields from OpenRouter's usage accounting page: usage.prompt_tokens, completion_tokens, cost. No request flag is
  needed. Nothing else of the usage object is kept.

## 401, 402, 403
- The first such answer sets `LLM.refused`. No retry. Every later live call fails without a request. Cached replies still answer.
- Status `incomplete`, message `incomplete: <fixed words> (HTTP n)`, one warn note, exit code 1 (same number as failed;
  the word differs). The provider's text is not written for these, as it can hold balance or key figures.
- The "LLM failed" stop is skipped, so lookups, checks and writers run. A Stop or a crash also writes all outputs.
- Also covered: the same codes inside a 200 error body.
- Not a refusal: a 403 for moderation or model refusal (error_type or flagged_input). It fails that one call only.
- Exception: 402 with limit_source openrouter_in_flight_budget is waited for (Retry-After, the 429 table), because
  OpenRouter documents it as clearing by itself. If it does not clear in 4 waits it counts as refused.

## Cut reply (finish_reason "length")
Counted, noted in one run warning with the prompt kinds. What json_fix can read is kept (as before) and cached with
`cut: true`, so a replay says it too. A cut reply that gives nothing usable returns at once: no "Return only the JSON"
re-ask and no empty-reply retries. An empty cut reply (all reasoning) keeps the old 2 retries.

## Unfinished runs
`out/report.unfinished(run_dir)`: "no finished run" (agent.jsonl and no readable summary.json), "incomplete run"
(status incomplete), or "". run_set names either and does not score it. `pwml` stops on the first and prefixes
"incomplete run;" on the second (the files are valid for what the run had). run() now deletes an old summary.json at
start, else a killed rerun into the same folder looked finished.

## Evidence
- tests/unit: 417 passed, 0 surviving (j95/unit.json).
- Real 401 with a made-up key (j95/probe.py). Body: `{"error":{"message":"User not found.","code":401}}` (refused_401_body.json).
  - Two asks: 1 HTTP request.
  - Pasted-text run (run_refused_text/): 1 HTTP request in the whole run, incomplete, pathway.json, SBML, drawing,
    notes, checks, summary written, 7 database reactions, key in no file, about 6.5 min of free database work.
    Made before the last refactor of client.py (reply reading moved into read_answer).
  - Name-only run (probe_name.log), final code: 1 request, incomplete, pathway.json, SBML, summary, notes, checks, empty.
- A first text probe with an empty HTTP cache hit the 500 s limit and was killed cleanly; rerun used MAIN's cache.

## Could not be tested
- A real 402, a real 403, the in-flight 402 wait, a real cut reply, and real usage figures: all need credit.
  read_answer and refusal are tested on documented bodies. The wait loop and the cut branch in ask_json have no test
  (a scripted transport would be a new fake-reply test).
- No saved reply body with a usage object exists (the LLM cache keeps data and text only).

## Not done, and other files that need a line
- Spending guard (item 4): not built. "The loop is told no calls are left" is in llm/agent.py `_loop`
  (`left = cap - st["calls"]`), which job 92 owns. It needs a setting in config.py, a spent-total check in client.py
  and that one line.
- A search that stopped judging but kept papers says so only in search.json, not in the run notes.
- tests/set/backed.py (job 91) copies the old fastscore rule and would count an incomplete run.
- Review's non-blocking points not taken: the two unguarded imports at run.py:255, the 3 paid tries of an empty cut reply.
- web/app.py has no colour for the incomplete state. cli.py `pwml` still exits 0 when it prints "stopped" (as before).

## Lines
| | added | removed |
|---|---|---|
| t2pw_slim/ | 157 | 44 |
| tests/ | 66 | 3 |
| checks_live/ | 1 | 1 |

The table is fdbd9553. The review commit 7ea100d0: t2pw_slim/ +32 -15, tests/ +17 -4. Script copies 891a7d25: +28 -5.
Total: t2pw_slim/ +189 -59, tests/ +83 -7, checks_live/ +1 -1. tests/unit on the final code: 442 passed, 0 surviving.
run.py stays at 400, client.py 261. Scripts: j95/edit.py, trim.py, ex.py, fix.py, probe.py, cond.py, scripts.py, replay.py.

## ERRORS row (text, not written to the repo)
| A75 | A paid run could not be costed, ran on after the credit was gone, and a killed run looked finished | 402 was one of many "LLM call failed" notes; a cut reply was re-asked as bad JSON; run_set and `pwml` read any pathway.json | The client read no usage, status codes 401/402/403 were ordinary errors, finish_reason was ignored, and job 87 writes pathway.json during the loop | Job 95: llm.use in summary.json, refused run ends its model calls and is `incomplete`, cut replies counted, `unfinished()` in run_set and `pwml`. Review fixes: one failed relevance or Rhea call keeps what is in hand, a provider error never ends a run, batch scripts rerun and set apart a refused row. Open: spending limit |
