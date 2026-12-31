# Papers round, 2026-12-31: find and check papers by the row's database steps

Asked by Angad: count first on the 30 standard rows, then a checker that scores full text, then a live test against today's code. Marks were written before each run. Labels are the scripts' unless a review is named.

| Job | What | Result | Runs it rests on |
|---|---|---|---|
| 410 | Counts A (judge the 1,182 never judged), B (BioREx index, exact ChEBI ids), C (Europe PMC BODY search by step) | A pass (46 free over 17 rows, 30 open access), B no (108 of 570 steps), C pass (354 of 570). Reviewed, reproduced | saved files of one run (gemma@std1) |
| 411 | B again, charged and neutral ChEBI forms joined (method changed after the first result, mark unchanged) | pass: 306 of 570 steps, 1,173 new free papers over 28 rows. Reviewed, reproduced; 7 steps matched through a cofactor pair alone | same saved run |
| 412 | The checker, branch slim/fetch-j412 (49f13264, 5292c52c, fix b05889a6), +258/-27 in t2pw_slim with the fix, 810 unit tests | step 3: S1 37 of 40 accepted paragraphs state the step (Opus review), S2 16 of 30 rows against 11, S3 at most 12 fetches, $0.08. Reaction index not built (over 60 lines) | saved candidates of one run |
| 413 | Step 4 scored with backed.py: today's code (o1, o2) against the checker (n1, n2), each run its own empty model cache | standard 30: M1 pass (paper-backed 34/33 to 58/54), **M2 no** (backed share 75.1/76.7 to 72.5/70.3, -4.5 points against -3), M3 6 lost and 8 gained. Obscure 12: M1 no (+5.0), M2 no (-4.6) | two live runs a side, 148 runs |

**Not merged.** M2 failed on both sets. The branch stays as it is.

**The review of job 413 was stopped by a safety check** (Opus 5.5 safeguards, flagged as biology work) before it wrote a verdict. Per Angad's standing rule it was not retried, reworded or moved to another model, and its part was not done by anyone else. So the step 4 scores rest on the scoring coder's count only: no independent recount, and no reading yet of why the new solid steps do not hold up. The fix diff b05889a6 was not reviewed either.

Money: the round's logs show $7.33 of $10 spent. Weekly usage 82% at the end.
