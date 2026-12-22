# Job 87 result: merge inside the turn, 40-call cap, stop after 4 dry searches

Branch slim/fetch-j87, head e9d55b40: b3b9eb71 (job), da876f27 (merge of slim/loop 5e4ad638, job 86), 91ec0c44 (review
changes), e9d55b40 (README and scorers). Not pushed, not merged. No model calls.

## Stop rule after the review (44 rows, recorded replies, merged code)
The number stays 4. A finder call (pubmed_search, kegg_map, a go list of processes) that lists something new is not counted;
tool errors and repeats are not counted (MAX_AGAIN = 4 is back); an empty finder is counted. The result says it is a finder
(Out.finder in agent_tools.py), agent.py holds no tool names.

| replay | steps | solid | calls | real steps kept, of 37 |
|---|---|---|---|---|
| stop off (old behaviour) | 1100 | 617 | 341 | 37 |
| **the rule as committed** | 1040 | 580 | 275 | **18** |
| same, finder with only repeats of its list not counted | 1040 | 580 | 275 | 18 |
| same, without MAX_AGAIN | 1040 | 580 | 275 | 18 |
| same, empty finder not counted either | 1059 | 597 | 296 | 28 |
| number 6 | 1083 | 608 | 333 | 33 |

The expected figure was about 30. The whole gap to 28 is one clause: "an empty finder counts". Row 207 alone loses 5 real
steps to it. The reviewer's 30 treated every pubmed_search and kegg_map call as free, empty or not. If the product owner
agrees that an empty finder is free, the change is two lines (mark empty finder results, and `_counts` returns False for any
finder). Not done: the instruction says empty counts.
Limits: the recorded model never saw agent-3 or the new prompt, never called go (that path is untested here), and was
recorded at cap 20. The 37 labels are the reviewer's. lost_solid.txt now lists the 38 solid steps the committed rule loses.

## Review changes
- admit() is deleted. _merge has a comment after _apply where job 88's scope rule goes, over the whole pathway.
- A merge that raises no longer loses the loop's notes. The write warning names the error type only.
- README: 1200 s, cap 40, the stop rule.
- Scorers (C:/t/fast/fastscore.py, pbscore.py and the copies in docs/output_quality/evidence/2026-12-21/fast/): a run is
  unfinished when it has agent.jsonl and no summary.json. A plain "require summary.json" would have dropped 46 saved folders
  that hold only pathway.json (j29/runs 32, j19/runs 12, j64/sc 2; replay copies), out of 1033. Checked: a finished run
  scores, a run without summary.json does not, a pathway.json-only folder still scores.
- Not done: review finding 2 (reset the count when a step only gains a source; it changes what "add" means), the scrub of the
  JSON text (scrubbing text is not the same as scrubbing values: it rewrites a quoted value equal to the database user), and
  run_set and the pwml command, which still take any pathway.json.

## Built (t2pw_slim/llm/agent.py, config.py)
- After each reply the pathway is rebuilt: the one the loop found (base) plus every step proposed so far, through the same
  `_apply`. No second promotion path: a better source replaces the stored step in `_take` (unchanged) and the rebuild raises it.
- `<run>/pathway.json` is written before the first prompt, after each merge and after the summary note. Temp file and replace,
  scrubbed by run.py's own `_scrub` on a copy.
- "Steps you have already proposed" is deleted. The step list covers it.
- Step list: every solid step plus the newest 40; hidden old possible steps are counted in one line.
- pick_up stays at the end, on the pathway the loop found. "Never proposed" is only known at the end, and this keeps its output
  unchanged.
- Cap 40 (config.py).
- WALL 1200 s. agent.jsonl holds tool ms only, so turn time is file creation to last write over turns: 96 saved runs with live
  model turns, median 3.7 s a turn, p90 8.7, slowest normal 16 (one outlier 158), 1.38 turns a call. 40 calls are about 55 turns.
  Only one saved live run had 15 or more calls, so this is an estimate from short runs.

## Proof
Method: capture.py reran each saved run's own frozen code (frz-ck69 for dev24, frz-ck72 for fresh24) to the end of
stage_extract, LLM and HTTP from cache only, no network. 43 of 48 rows reproduced their saved agent.jsonl line for line (ms
ignored); 208 matched 1239 of 1240 lines, 223 19 of 25. Those give the loop's entry pathway and full recorded replies.
(This ran with PYTHONPATH on the frozen trees, only for capture.) 44 rows replayed; 107, 124, 203, 224 could not (an earlier
LLM call is not in the cache).

The proof below is of the merge, on the first commit (before job 86 was merged in).
replay.py fed the same replies turn by turn through the old loop (base commit, before editing) and the new one.
- Stop rule off: 44 of 44 rows identical in compounds, proteins, reactions (with status, enzymes, evidence), places and papers.
  Notes identical in 40; the other 4 differ only in the old "repeated earlier calls" stop note against the replay running out
  of replies.
- Every prompt's step list equals the one built from pathway.json on disk; the final file equals the final pathway (44 of 44).
- Crash: a plain error raised at reply 3, 6 and 9 on rows 105, 106, 117, 207; the merged steps and the file were kept.
- End to end through run.py's stage_extract on the new code, 48 rows from cache: no "search loop" stage error, pathway.json
  written wherever the loop ran. The loop stops at the first prompt the cache does not hold.
- Unit tests on the final code: 407 passed, 0 survivors.
- After the merge of job 86, stop off: 44 rows give the same 1100 steps, 617 solid, 341 calls; 38 rows identical, 6 differ
  only inside steps (evidence or names, no step lost, added or restatused), from job 86's grounding changes.

## unmade and unused by turn (new loop, stop rule off; old loop: one value for the whole loop in both rows)
Row 105: turn 1 steps 8, unmade 3, unused 3. Turn 4 steps 13. Turn 8 steps 14, unmade 5 (+ acylglycerone phosphate, long-chain
alcohol), unused 5 (+ long-chain acid anion, O-alkylglycerone phosphate). Turn 10 steps 15.
Row 207: turn 1 steps 10, unmade 6, unused 9. Turn 7 steps 11, unmade 7. Turn 9 steps 14, unmade 7 (CDP-ethanolamine left,
1,2-diacylglycerol came), unused 10. Turn 10 steps 15, unmade 8. Turn 11 steps 18, unmade 9 (phosphatidylinositol left),
unused 12. Turn 12 steps 19, unused 13. Turn 14 steps 20, unmade 9, unused 14.

## Old against the committed rule, row by row (steps/solid, before lookups; calls)
| row | old steps/solid | new steps/solid | calls old/new |
| 101 | 5/1 | 5/1 | 10/10 |
| 102 | 4/4 | 4/4 | 8/8 |
| 103 | 4/4 | 2/2 | 12/8 |
| 104 | 8/4 | 1/1 | 10/7 |
| 105 | 19/8 | 19/8 | 10/10 |
| 106 | 71/45 | 70/45 | 9/9 |
| 108 | 51/28 | 51/28 | 5/5 |
| 109 | 53/27 | 45/24 | 10/6 |
| 110 | 31/24 | 31/24 | 8/8 |
| 111 | 57/33 | 56/32 | 7/5 |
| 112 | 27/26 | 27/26 | 6/6 |
| 113 | 4/2 | 4/2 | 5/5 |
| 114 | 5/3 | 1/1 | 15/11 |
| 115 | 51/7 | 51/7 | 3/3 |
| 116 | 17/6 | 17/6 | 3/3 |
| 117 | 42/17 | 42/17 | 6/6 |
| 118 | 5/3 | 5/3 | 6/6 |
| 119 | 6/5 | 6/5 | 10/10 |
| 120 | 11/10 | 11/10 | 7/7 |
| 121 | 51/26 | 43/22 | 13/4 |
| 122 | 54/28 | 54/28 | 3/3 |
| 123 | 47/22 | 47/22 | 2/2 |
| 201 | 2/2 | 1/1 | 8/4 |
| 202 | 12/12 | 12/12 | 8/6 |
| 204 | 40/30 | 40/30 | 9/9 |
| 205 | 59/15 | 59/15 | 3/3 |
| 206 | 37/15 | 37/15 | 4/4 |
| 207 | 21/19 | 10/8 | 13/4 |
| 208 | 31/17 | 31/17 | 8/8 |
| 209 | 11/6 | 11/6 | 9/9 |
| 210 | 1/1 | 1/1 | 7/7 |
| 211 | 1/1 | 1/1 | 9/9 |
| 212 | 5/2 | 0/0 | 15/7 |
| 213 | 6/4 | 6/4 | 4/4 |
| 214 | 38/16 | 38/16 | 6/6 |
| 215 | 75/50 | 75/50 | 5/5 |
| 216 | 2/1 | 2/1 | 10/10 |
| 217 | 15/13 | 9/9 | 9/4 |
| 218 | 5/2 | 1/0 | 12/6 |
| 219 | 8/6 | 8/6 | 7/7 |
| 220 | 10/5 | 8/3 | 10/4 |
| 221 | 28/26 | 28/26 | 5/5 |
| 222 | 45/17 | 45/17 | 4/4 |
| 223 | 25/24 | 25/24 | 8/8 |

Prompt size (system plus user), stop rule off: mean 9642 characters against 8655, max 19458 against 17735 (includes job 86's longer prompt).

## Not tested
- How gemma behaves with the new prompt (a changed step list and no "already proposed" list), and calls 21 to 40.
- PathBank found/extra and BACKED/COVERED: the replays stop before the lookups, and job 91's script does not exist yet here.
- A real process kill and a Windows reader holding pathway.json open during a write.

## Lines
Against slim/loop 5e4ad638. t2pw_slim/: +102 -27 (agent.py 348 lines). tests/: +54 -0. README +2 -2. docs scorer copies +4 -1.

## Scripts (this folder)
capture.py, replay.py, compare.py, turns.py, measure.py, lost.py, notes.py, w.sh (bounded wrapper), run.sh. Logs: *.log, out/.

## ERRORS row
| A68 | The search loop's model never sees its own steps land | Step list, "unmade" and "unused" were the same at every turn | Steps were merged only after the loop ended | Job 87: merge after each reply (rebuilt from the entry pathway plus all proposals), pathway.json as the working file, cap 40, 1200 s, stop after 4 counted searches that add nothing (new finder lists, errors and repeats not counted); scorers skip a run that died mid-loop | Merge: 44 of 44 replayed rows identical. The stop rule keeps 18 of the reviewer's 37 real lost steps (580 solid of 617, 275 calls of 341); 28 if empty finder calls were free |
