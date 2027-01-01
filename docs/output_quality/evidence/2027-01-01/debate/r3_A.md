# Round 3, debater A

## 1. What the ruling and job 429 change in the consensus
Done, or passed to job 430:
- Consensus 2a and 2c (fill, snapshot with hash, two passes, reports kept apart) are now job 430's build and rescore (j430/JOB.md, marks 1 and 2), and they are written rule 2 of STANDARD.md.
- The mark question is settled (STANDARD.md precision mark, job 427's version). Our "under each version" branches are closed.
Moot:
- Job 429 ended NO at mark 1, with no pair runs (j429/RESULT.md). So 2d (the census on 429's fix runs), the 429 re-read, and all of section 3's picks keyed on 429's pairs have nothing to read.
- The stop bar for a species build (5 or 10 above the floor) is moot for now. The EC route backed a wrong step (504 r4 by R09737) and 0 of the 4 right sample steps.
Still stands:
- 2b, the A/A null. Job 430 does not replay any run (j430/JOB.md: "No pipeline runs"). Rule 1 of STANDARD.md assumes a base replay "differs only where the change bites". No record measures that for a replay with no change.
- The B question, restated under the ruling: job 425 now passes on backed count (264 to 265, 271 to 273, j427), but it still fails pieces (37.5 to 38.5, j425). The scorer does not touch that.
New:
- Job 423 may now pass all three marks. Pair a: backed 264 to 267, 0 wrong. Pair b loses six backed steps, but each has a named reason (the early stop, A240). Pieces improve (39, 36 to 36, 35) and gaps stay the same (ROUND4). The ruled mark accepts a named loss. The goal's test ("without losing right ones") does not.

## 2. Next job after job 430: job 431, an A/A replay, then a pick from 430's figures
Change: none. Replay frz-7803b on copies of the finished caches of gemma@b1 (old 30) and gemma@w1 (new 30, clean 23 and 7 repeats reported apart). Score each replay with its original in one pass, using job 430's scorer in prefetch or frozen mode with the answer hash recorded.
Marks, fixed now:
1. 0 live model calls on every row. Otherwise it is not a replay, and that cause is the next job.
2. The solid step set is identical in at least 29 of 30 old rows and at least 22 of 23 clean rows.
3. Per run, backed count and unjudgeable count each within 1 of the original.
Cost: 60 row runs, 0 live model calls, spend 0.00. KEGG: no new requests expected after job 430's fill. One Sonnet coder, one Opus review, at most 2 rows at once.
Drift and pass: a replay from the run's own cache has no live model answers, so the 50-step drift cannot enter. Both sides are read from one answer set with one hash.
Then, decided by job 430's answer for job 423 on the frozen pass:
- If job 423 shows 0 added steps wrong, pair a backed count at or above base, and every step lost in pair b named: send 423's diff (+2 -2) to an Opus review. Report the six lost halves to Angad as a named loss. The decision to merge a named loss of right steps is his.
- If job 423 fails the ruled mark on the frozen pass: no code job. Write up (D) from job 430's pass and job 431's replay.
The figure that changes my proposal: job 430's job 423 pair report, pair a backed count change on the frozen pass. If it is below 0 with an unnamed loss, 423 is closed and the next job is the write-up. A second figure: if the A/A passes with 30 of 30 rows, job 431 becomes the standing check before every pair, not a job of its own.

## 3. What still splits us
Whether a change that passes the ruled mark by naming lost right steps should be merged. Job 423's pair b loses six right steps through the loop, and job 425 did not bring them back (j425, 2 of 2). B would merge 425 with it. I would send it to Angad as a named loss, not merge it on our reading. That is the goal's test, not the mark's.
