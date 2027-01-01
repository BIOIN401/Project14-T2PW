# Round 3, debater B (FIX THE LOOP)
## 1. What the ruling and job 429 change in the round-2 consensus
- Done by job 430: the KEGG fill, the frozen copy with its hash, the two passes, and the pair reports under the ruled mark for jobs 423 to 426 (j430 JOB.md).
- Moot now that job 429 ended NO before any pair run (j429 RESULT.md):
  - C's census on 429's fix runs;
  - the species-build branch of item 3;
  - my early-stop (A240) check on 429's logs. There are no pair logs to read.
- Still stands: the A/A replays (consensus 2b). Job 430 makes no pipeline runs, so nothing yet gives the backed-count gate a floor. The ruled gate is a count, and round 5's counts moved by +1 to +3 (j427: 264 to 265, 271 to 273).
- New, and against my round-2 trigger. The ruling fired "job 425 on the new set", but job 425 already fails connectivity on the old 30. In pair b, pieces went from 36 to 37 through row 504's unclear, unconnected redox step (j425 table). Rerunning it on another set after that result would be shopping for a set. So I close job 425 as NO and drop it from item 3.
- New, in the other direction. Under the ruled mark, job 423 may now pass. Pair a: backed 264 to 267, 0 wrong. Pair b: backed 271 to 268, with the six lost steps named (the loop's early stop, A240) (j427). Its connectivity and gap marks passed already: pieces 39 and 36 went to 36 and 35, largest gap 1 and 1 (R4). If it merges, the known loop loss comes into slim/loop with it.
## 2. Next job after job 430: job 431, the A/A floor (0 spend)
- What: replay slim/loop pipeline code (frz-7803b, code equal to slim/loop) on a copy of gemma@b1's finished model cache (old 30). Then do the same on gemma@w1's (new 30). If b1's replay matches on all 30 rows with an equal backed count, skip b2 and w2; if not, do them too.
- Scoring: each replay is scored with its original from job 430's frozen copy, in one pass, twice. Any request the copy lacks is prefetched first, and the new hash is recorded.
- Marks, fixed now:
  - 0 live model calls in every replay.
  - Identical solid steps in at least 29 of 30 rows on the old set and 22 of 23 on the clean 23. The 7 repeat rows are reported apart.
  - Backed count within 1.
  - Share over judgeable steps within 0.3, with the unjudgeable count beside it.
  - Pass 1 and pass 2 agree on every row.
  - If a mark fails, the pair design is noisy. That fault goes into ERRORS.md and becomes the next job.
- Use: the A/A backed-count spread is the floor. A pair's backed-count change at or under it is not read as a gain or a loss.
- Cost: 60 row replays (120 if b2 and w2 run) at 0 live model calls, so 0 model spend. Near 0 KEGG requests. One Sonnet coder and one Opus review. At most 2 rows at once, with a usage reading before each batch.
- Beside it: an Opus review of job 423's diff (+2 -2), if job 430's figures qualify (below). The review needs no runs.
- Job 430 figures it depends on:
  - (a) Job 430 mark 2, whether pass 1 equals pass 2 with 0 missed answers. If it fails, the ruler is not frozen yet, and fixing the scorer comes before job 431.
  - (b) Job 430's frozen pair report for job 423: backed-count change per pair, and whether every lost backed step is named.
    - If pair a reads at or above base, pair b loses only the six named A240 steps, and 0 steps are wrong: job 423 goes to review. A240 then stays OPEN as a known loss in slim/loop. A new loop job starts only if a fresh cache-replay pair shows a right step lost to a stop again.
    - If either pair loses an unnamed backed step, or a step is wrong by record: no review, and job 423 stays NO.
  - (c) Job 430's report for job 425. If it shows both pairs at or above base with 0 wrong, my view does not change: connectivity still fails (pair b +1 piece).
## 3. The one question that still splits me
Is a right backed step lost to the loop's early stop a reason that lets a backed-count fall pass the ruled mark, as in job 423 pair b? The wording says yes, because the loss is named with its reason. I say the fall is allowed, but the merge carries a known fault, and A240 must stay open, with its next case read on a fresh pair. Others may say the loss should block job 423 until the loop is fixed. Job 425 shows the loop cannot yet be fixed for that case (row 501, 2 of 2).
