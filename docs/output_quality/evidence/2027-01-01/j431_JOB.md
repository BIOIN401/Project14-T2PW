# Job 431: A/A replay, the floor of the pair design (debate round 3 consensus). No code change
Scratch C:/t/slimfetch/j431/. No worktree, no branch, no commit. Common rules: C:/t/slimfetch/ROUND5_COMMON.md; STANDARD.md "How every comparison is measured".

## Question
STANDARD.md rule 1 assumes a base run replayed on a copy of a finished model cache differs from that run only where a change bites. No record measures that with no change at all. How far does a replay of the same code on its own cache move?

## Do (part 1, now)
- Copy the finished model cache of gemma@b1 (C:/t/r4/llm/gemma@b1) to a new arm gemma@a1, and of gemma@w1 to gemma@aw1. Never write into the originals.
- Replay with the base tree C:/t/frz-7803b (never move it): old 30 rows (501-525, 401 403 408 411 412) as arm gemma@a1 with the play423 runner (C:/t/slimfetch/j423/: play423.py, row423.sh, std423p.sh); new 30 rows (526-555) as gemma@aw1 with the play426 runner (C:/t/slimfetch/j426/play426.py, list well2.txt). Copy templates into j431 and change paths only. At most 2 rows at once. Check no other runner of this job is alive before a batch.
- Record per row: live model calls (must be 0), tool calls, solid count, end reason. Compare with the original's DONE line and pathway.json: rows whose solid step set is identical, matched by the steps' reaction records and main compound keys, not names alone.
- Note: w1 is clean (w2 had overlapping batches for rows 538-542; not used here).

## Part 2 (later, when job 430 has landed; you will be sent a message)
Score a1 with b1, and aw1 with w1, in one pass with job 430's scorer (prefetch or frozen mode, answer hash recorded), twice. Report old 30, new 30, clean 23 (without 526, 527, 529, 535, 537, 546, 554) and the 7 repeat rows apart. If b1's replay is not identical, also replay b2 and w2 the same way.

## Marks (fixed now)
1. 0 live model calls in every replay row. (Else it is not a replay; report the rows and stop.)
2. Identical solid step sets in at least 29 of 30 old rows, and at least 22 of the clean 23.
3. (part 2) backed count and unjudgeable count each within 1 of the original, per run; pass 1 equals pass 2.
A failed mark means the pair design is noisy: write the ERRORS row text in RESULT.md (the main session adds it) and say what differs and why.

## Report
RESULT.md written as you go; usage reading (`bash C:/t/vis-runs/test-build/usage.sh`) before each batch; round spend from C:/t/r4 logs (must stay under 9.00; replays should cost 0). Final report at most 12 lines.
