# Job 95 review: APPROVE WITH CONDITIONS
Head fdbd9553. Merge onto slim/loop 3292c3dd (job 92 in) is clean, 440 unit tests pass there, 0 surviving. No conflict with j91 or j93.
## Conditions before the merge (all in one small commit, about +11 -5)
1. HIGH, inputs/search.py:272 (point 5a). Any LLMError in the paper search ends a name-only run, not only a refusal.
   Replay of s_pterin: 26 relevance answers came back, the 27th failed, everything was thrown away, 0 papers, no drawing.
   Fix: try/except LLMError around `judge` in `find_papers`, with one reason line (+5 -1). Do NOT catch it inside `judge`:
   I tried, and it breaks the gap search rule (test_a_failed_relevance_call_ends_only_that_gap_search).
   Measured with the fix: s_pterin keeps 3 papers; s_shikimate by name goes from 0 to 7 steps with a drawing; units pass.
2. HIGH, llm/client.py:83-87. The 403 rule latches on everything it does not know. OpenRouter documents a 403 for one blocked
   text (guardrail, metadata `patterns`) that has neither exempt field: it would end a healthy run. A provider's own 401 in a
   200 body latches too. Fix, one line: return "" when `provider_name` or `provider_code` is in meta, or when the status is
   403 and meta has no `limit_source`. The documented key and budget 403s all carry `limit_source`. Tested, units pass.
3. MEDIUM, llm/client.py:116-119, new leak. A 429 or 5xx used to give "HTTP 429" only. Now up to 300 characters of the
   provider's body go into the LLMError, so into notes.md, pathway.json and agent.jsonl. One documented 429 text states the
   account's standing. 400 and moderation 403 bodies were already written. Fix: keep the status and `error_type` only.
4. MEDIUM, client.py:40. "The credit is out" is wrong for two documented 402s with money left: one call reserved at more than
   the budget (we send no max_tokens, so the full cap is reserved), and in-flight calls that did not clear. Likely after a
   small top-up. Fix the words: "OpenRouter says the credit does not cover this call (HTTP 402)".
5. MEDIUM, lookup/rhea.py:162 (5b). One failed choice ends the Rhea fill for every later step, also on a run that ends `ok`.
   Fix: except LLMError, return None (+5 -1). Tested on the same copy.
## Before any batch (main session, scripts in C:/t/fast, not this diff) (5c)
6. HIGH, row.sh:6. It skips a row when n.json exists, so an incomplete row is never run again after the top-up. Skip only if
   n.log has no `^incomplete`; exit 255 on `^incomplete` so xargs stops the batch; add `incomplete` to the last grep.
   fastscore.py:32 and pbscore.py:42: treat summary status `incomplete` as "no finished run", one line each.
   One or two pathways started by hand do not need this.
## Not blocking
- Spending guard (5d): not needed first. Set a credit limit on the key at OpenRouter; reaching it now ends the run cleanly.
- 402 wait (client.py:197): 4 waits, 30 to 34 s in all, or 4 times Retry-After with no upper bound (at 60 s, 4 minutes per
  call). It does use the loop's 1200 s, which is checked only between turns. A cap of 60 to 120 s is one `min`.
- run.py:255-256: imports sit outside the `try` blocks and `write_outputs` now runs outside run()'s last guard, so a failed
  import would leave no summary.json. Move each import into its own `try`, no new lines.
- An empty cut reply is still paid for 3 times; the documentation says a retry does not help. A killed run reports no cost.
## Checked and good
- Key: fixed words on a refusal, `_scrub` still runs before every write. The coder's 401 run folder shows no key.
- Usage: `prompt_tokens`, `completion_tokens`, `cost` (credits charged) match the documentation; no request flag is needed.
  Re-asks and empty replies are counted, one entry per reply. Timed out calls are not; RESULT.md says so, summary.json does not.
- Old summary.json: no resume exists, default folders are time stamped, row.sh skips finished rows. A rerun into an old folder
  already overwrote its pathway.json, so nothing new is lost.
- Unchanged when all goes well: cache key untouched. s_shikimate, s_carotenoid, s_heme: pathway.json (without start time and
  use), SBML, SVG, notes, checks and summary equal to base. These rows had few or no cached replies, and no live reply was tested.
- Rules: run.py 400 lines, client.py 252, no `t2pw` import, no pathway or compound names, no mocks added.
## Size
t2pw_slim/ +157 -44, tests/ +66 -3, checks_live/ +1 -1. Little to delete: fix 2 replaces a rule and fix 3 merges two error lines.
Product owner: the key's credit limit, and a top-up well above the reserve of one call.
Evidence: replay.py, cmp.py, pure.py, unit_*.log and out/ in this folder. `patched/` holds fixes 1, 2 and 5 as tested.
