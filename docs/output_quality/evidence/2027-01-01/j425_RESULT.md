# Job 425 (round 5 arm 2): the search loop stops early (ERRORS A240)

## Cause (written before any code)
Saved case gemma@k2/runs/501/agent.jsonl: 6 calls, 0 steps, stop at turn 7 "6 searches in a row added nothing".
| call | tool | answer |
|---|---|---|
| 1 | kegg ath00560 | (no result) |
| 2 | kegg_map, organism "ata" | no map of that name |
| 3 | kegg "jasmonic acid" | 6 reactions |
| 4, 5 | rhea, two intermediates | (no result) |
| 6 | go GO:0009912 | 0 reaction records |

5 of the 6 counted searches showed the model no record at all. The first line that does the wrong thing is
`llm/agent.py` `_counts`: `return not err` is True for an empty answer, so `searched` is set and the next reply
raises `dry` (line 174). A tool error does not count; an empty answer, which shows the same nothing, does.

Why o1/b2 did not stop there: with R07887 solid, OPC8-CoA leaves the "no step makes" list (gaps.out: unmade 5 -> 4).
b2 and o2 searched `kegg OPC8-CoA` at call 3 and got the halves' neighbourhood; k2 never asked it. That is the model's
answer to a new opening state, and no rule should steer it. The general fault is that 5 empty guesses ended the loop
with 34 of 40 calls unused, before the model had another try (PO 2026-12-24: the loop must not end early).

## Count (count.py, count.out; every saved run under C:/t/r4/out, totals only)
602 runs: 406 end by done or other, 141 by the dry stop, 44 bad reply, 11 repeats. In 128 of the 141 dry stops at
least one of the last 6 answered calls showed no record id (by number of such calls 1:32, 2:45, 3:38, 4:8, 5:4, 6:1).

## Fix
A search whose answer shows no record does not count toward MAX_DRY, as a tool error does not. The other ends stay:
40 calls, 4 repeats in a row, 1200 s.

## Done
Commit 6ae2eac6 (code and test), slim/fetch-j425. t2pw_slim +7 -6, tests +5 -5. tests/unit 805 passed, 0 survivors.
README does not describe the stop, so no change there.

## Saved case on job 423's code (C:/t/frz-0030c at dc6f4822 = 0030cc2c + this change), arm gemma@c425
| run | tool calls | steps proposed | six halves solid | end | cost |
|---|---|---|---|---|---|
| k2 (before) | 6 | 0 | no | dry stop | |
| run 1 (c425_run1_out) | 10 | 16 | no | model said done | 0.0097 |
| run 2 (fresh copy of o2 cache) | 14 | 24 | no | model said done | 0.0116 |
The loop no longer stops early, but the model asks go and Rhea, never KEGG, for the intermediates. The halves come
back only as dashed steps on generic Rhea equations (run 1), which the source check rejects as it should.
Run 2 also adds r46, a solid repeat of r14 under another product name (R07899).
**Pass mark 1: no.** For row 501 this is the brief's "no": the model's answer to a new opening state.

## 30 rows, two pairs (fix 6ae2eac6 on frz-0030c, base frz-7803b on a copy of each fix run's cache; base 0 live calls)
Fix caches started from gemma@b1 (pair a) and gemma@b2 (pair b). 120 of 120 rows finished, 0 survivors.
| | base a | fix a | base b | fix b |
|---|---|---|---|---|
| tool calls (ends.out) | 210 | 224 | 226 | 247 |
| dry stops | 4 | 1 | 6 | 1 |
| solid | 340 | 344 | 344 | 349 |
| backed | 254 | 255 | 260 | 262 |
| share % | 74.7 | 74.1 | 75.6 | 75.1 |
| known found (kscore, of 183) | 155 | 155 | 160 | 160 |
| title made yes | 16 | 16 | 16 | 16 |
| pieces total (rows) | 39 (29) | 40 (30) | 36 (29) | 37 (29) |
| largest gap / gaps over two | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| live calls, cost | 0, 0 | 22, 0.0114 | 0, 0 | 31, 0.0225 |

- Mark 1 no (above). Mark 2 no: share 75.14 to 74.60; no gained step wrong. Mark 3 no: pieces 37.5 to 38.5
  (agg.out). On rows both sides have, pair a is equal (row 401 went from failed to two steps) and pair b is +1
  (row 504). No title row lost. Mark 4 yes.
- Rows with the same solid steps: 28 of 30 in pair a, 26 of 30 in pair b.
- Spend of the round after these runs: 7.60 of 9.00. Weekly usage 3% before, 4% after.

### Every changed solid step (d_a.out, d_b.out, label.out; scorer parts a record, b species gene, c main set)
| pair, row | step | record | scorer | label |
|---|---|---|---|---|
| a 525 r8 | G6P to gluconolactone 6P | R00835, pae PA3183 | pass pass pass | repeat of r6 (same chain, other anomer name) |
| a 525 r9 | gluconate + ATP to 6PG | RHEA:19433, pae PA2321 | c fail | right |
| a 401 r1 | glutamine synthetase | RHEA:16169, hsa 2752 | c cannot | right |
| a 401 r2 | glutaminase | RHEA:15889, hsa 27165 | c cannot | right |
| b 525 r2 | gluconate + ATP to 6PG (was dashed) | paper PMID:38047680, RHEA:19433 | c fail | right |
| b 525 r13 | G6P anomerisation | RHEA:16249, pae PA5422 | pass pass pass | right |
| b 513 r14 | glycogen synthase (n) to (n+1) | RHEA:18549 | c cannot | repeat of r12 |
| b 513 r16 | glycogenin chain elongation | RHEA:56560 | a cannot | right |
| b 513 r15 | glucosylation of glycogenin (replaces base r13 R03681, dashed in fix) | RHEA:23360 | c cannot | right, same step |
| b 411 r27 | CDP-choline + DAG to PC (replaces base r22 RHEA:32939) | R01321 | b fail: EC 2.7.8.2, ath genes filed under 2.7.8.1 | right, same step |
| b 504 r19 | phylloquinone + NADH to phylloquinol | R03816, ath AT4G27270 | pass pass pass | unclear (redox of the finished product); row 504 gains a piece here |

Net, without the two same-step swaps: 9 gained (right 6, repeat 2, unclear 1), wrong 0, lost 0.

## Verdict
Not merged on the marks as fixed. The change does what it says (dry stops 10 to 2, six right steps gained, none
lost), but it does not bring back row 501's halves, and the share and pieces marks miss by small amounts.
Next, if wanted: r7, r10 and r13 show no product in the saved pathway.json. Why was not traced; if it is the
frame, the fix belongs there and not in the search loop. Not tried here.

## Dead ends and limits
- MAX_DRY itself was not raised: in both reruns of row 501 the model ended the loop with "done".
- Class-level Rhea equations (RHEA:16105, RHEA:22432) are rejected by the source check; not loosened.
- The count over 602 saved runs reads the last 6 answered calls, an approximation of the counter.
- count.py globbed all folders under C:/t/r4/out; totals only were read.

Scripts: count.py, gaps.py, show.py, patch.py, patch2.py, chain.sh, row425.sh, play425.py, std425p.sh, agg425.py,
diff425.py, label.py, ends.py. Outputs: count.out, gaps.out, chain.out, score_*.out, d_*.out, agg.out, gap.out,
kscore.out, label.out, ends.out.
