# Job 96 review: APPROVE WITH CONDITIONS
The code is correct and better than the base. Before the paid run, fix 1 to 3 (net +2 lines, tried on a copy with `patch.py`) and do 4.
## Findings, ranked (paths under slim/t2pw_slim/)
1. **A run that loses the model halfway still says "ok: finished".** out/report.py:60-61 speaks only when the model gave no step at all.
   Replay of dev24/106 with the loop's model failing after 3 of 12 replies: status ok, message "finished". Also silent: an unreadable cut reply (client.py:255).
   Fix: condition `elif cause(llm):`, NOMODEL = "A model call failed, so steps may be missing.", and `self.last_error = CUT` before that return.
   No false alarms expected: 0 of 106 saved runs hold a failed model call.
2. **A hanging model costs 5 x 300 s, each try billed.** llm/client.py:203-205. The saved OpenRouter page says a dropped non-streaming request
   is billed for the complete reply. The loop's 1200 s is read only between turns, and extraction goes on to the next chunk, 25 min each.
   Fix: on the second try, if `isinstance(e, TimeoutError)`, set `self.refused` and raise. Tried: 2 requests. By the code, later calls then stop
   at once and the run ends "incomplete" with its files (that end was not run).
3. **Rhea: the "2 in a row" rule is too quick in a blip and has no limit when Rhea is slow.** lookup/http.py:24, 120-121, 139-142.
   Local server down for 20 s: the branch then failed all 30 queries. Failing every second query, or answering 429 for ever: never skipped.
   Fix: replace the counter with one limit on total Rhea time per run (900 s). Tried: the same blip fails 2 of 30, a slow host is cut off.
4. **C:/t/fast/row.sh kills a run at 2700 s** (not in the diff). 24 saved runs with 20 to 40 solid steps need a median of 28 Rhea requests,
   max 44. Rhea took 39 s per answer today and 1 of my 3 requests was a 522. That is 19 to 29 min without retries; the other stages take
   819 s at p90, 1899 s at most. A killed row counts as already run. Use 5400 s for the paid run.
5. Low. A reply that trickles is never timed out (llm/client.py:67): a blank every 0.5 s outlived a 2 s limit by 13 s. Only the wrapper stops it.
6. Low. Failed tries are missing from the cost record: 20 requests, 4 recorded. Read the balance before and after the run.
## Rulings (numbered as asked)
1. 60 s is right: at 30 s every query failed. The counter is reset on any answer below 500. Worst per query about 4 min, with no total limit.
   Skipping made no wrong step solid. It can drop good ones: with no Rhea at all, 6 rows lost 2 solid steps, both on dev24/114, each citing
   its own Rhea record. The base loses them in an outage too. Yes, a total time limit is better (finding 3).
2. The 1200 s does not cover it, and the bound is warranted (finding 2).
3. A retry can cost money. It is bounded: a lasting error is 5 requests, the worst mix across ask_json's re-asks is 20.
4. Only whole JSON sent with finish_reason "error": 5 requests, then lost. That is not a documented shape without an error object. Acceptable.
5. It cannot appear while every call has answered. It is missing from half-dead runs (finding 1). Status is unchanged, so run_set, row.sh,
   fastscore and backed.py read runs as before (read, not run). backed.py stops on a Rhea failure and never scores it as "cannot".
6. Clean. Only the error type is written; no host or login in the diff, notes, checks or tests.
7. Can go: the steps test in report.py (2 lines), the failure counter (replaced), client.py:115-116. The rest is needed.
## Numbers
t2pw_slim/ +102 -39, tests/ +116 -0, run.py 400. Merge with aa9373c7 is clean. Unit tests: 470 pass on the branch and on the merge.
Seven replays against the base, six not named by the coder: solid lost 0, gained 0, so wrong 0. All my runs ended with 0 survivors.
With fixes 1 to 3, 468 pass; the 2 that fail pin the old rules (test_j96.py:60 and :103) and must change with them.
Not tested: a real OpenRouter fault, a real MySQL drop, a full uncached run. For the product owner: nothing.
