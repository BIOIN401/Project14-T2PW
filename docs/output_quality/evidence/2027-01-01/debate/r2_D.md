# Round 2, debater D

## 1. The other three
A (measure first).
- Weakest claim: that round 5's jobs "were decided inside the ruler's noise". The 3-step move was across passes (b1 261 in j424b against 264 in j427). Job 427 rescored all 8 runs in one pass and labelled every changed step from its record: 0 wrong. And 423b's fall is six right backed steps lost, matched by step identity (j427_RESULT.md, ERRORS A240). That is a real effect, not noise. A cross-pass wobble cannot undo it.
- I accept: no A/A pair exists on record, so "not below base" has no measured floor. A's job 430 (frozen snapshot, two passes, A/A replay of b1, b2, w1, w2) is nearly my freeze job. A's marks are tighter than mine (29 of 30 rows, backed within 1, share within 0.3). I take them.
B (fix the loop).
- Weakest claim: that job 425's rule "protects" job 429 from A240. The one recorded A240 case was not fixed by it. On job 423's code with 425's rule, row 501's halves did not come back in 2 of 2 runs, because the model asked GO and Rhea and never KEGG (j425_RESULT.md, saved case). A240's second cause is the model's choice, and no rule should steer that.
- I checked B's new-set dry stops (grep of agent.jsonl). w1: 531 and 536. w2: 527, 541, 546, 547 and 553. It is correct. But 527 and 546 are repeat rows (BRIEF late fact), and 541 was rerun from a cache that was not fresh (j426 RESULT.md). So on clean, fresh rows: 2 and 2.
- I accept: job 425 found no wrong step, and its backed count rose in both pairs (265 against 264, 273 against 271, j427). B's own condition is good: run it only if job 429's pairs show an A240 loss.
C (species evidence).
- Weakest claim: 429 adds +8 to +25 solid steps a pair (best guess 15) and +0.4 to +1.5 share. The base for that is 10 group-A steps in job 421. Only 4 of them were right, 2 were repeats, and steps 1 and 2 already carried msm gene notes (j421_RESULT.md). C also reads job 417's 77% as "no complete EC and no id". Job 417 says only that 77% have a main compound with no id (pieces/j417_RESULT.md line 73). Job 429 can still match those steps by complete EC. So the pool is uncertain both ways. Also, "passes by construction" does not hold for part c: 525 r9 failed the main set (j427).
- I accept: C's census costs 0, makes no live request and is one pass by construction. C sets a clear stop rule: fewer than 5 backed a pair means species work is closed. C puts the reachable pool at group A plus about 6 partial-EC steps, not half the compounds. That corrects my round-1 section 6.

## 2. Revised proposal: an order of jobs (merge of A, D and C)
1. Job 429 runs as ordered. Its marks do not change.
2. Job 430, A's freeze, with my replay marks folded in. It runs beside 429, and only its last pass waits for 429's runs. Steps: fill the missed KEGG answers once through the machine-wide limit. Snapshot the cache with a hash. A/A replay of b1, b2, w1 and w2 on frz-7803b from copies of their own caches. Score the originals, the replays, job 427's 8 runs and job 429's 8 runs in pass 1. Score them again in pass 2 with live requests off. Report each reading from the same pass: share as written, backed count, share over judgable steps.
   Marks: (1) pass 1 and pass 2 agree on every row; (2) 0 misses in pass 2; (3) A/A per pair: 0 live model calls, at least 29 of 30 rows identical, backed within 1, share within 0.3. On the new set, the 23 clean rows are reported apart from the 7 repeats. If (3) fails, the pair design is noisy and that is the next job.
   Cost: 4 replay runs at 0 live model calls, spend 0.00 to 0.02. Under 150 KEGG requests. One Opus review.
3. C's census on job 429's fix runs: 0 spend, frozen snapshot, C's marks.
4. Then the fork. If 429 gains 10 or more backed a pair with 0 wrong, do one more species or loop job (B's, if an A240 loss shows). Otherwise write it up: one page, every figure from the job 430 pass with the snapshot hash.

## 3. Ranking of the round-1 proposals as the next job
1. A: my freeze and A's job 430 are the same job. A's marks are tighter, and its A/A floor serves every mark version and every later job.
2. C: it costs 0 and answers whether species work is closed. But it needs 429's runs, so it cannot come first.
3. D (mine): the write-up needs A's floor and 429's verdict first. As a next job it is A with weaker marks.
4. B: the gain it predicts (+0 to +3 backed a pair) is below what the other jobs read. The one big loss it aims at was not fixed (j425 saved case).

## 4. Consensus and what splits us
Accept: 429, then A's job 430 beside it, then C's census, then a write-up or one more build, by fixed thresholds. B runs only on a recorded A240 loss in 429's pairs.
What splits me from C and B: after 429, is a gain of 5 to 9 backed steps a pair (job 423 and 425 size) worth another build, or is that the point to stop and write up? I say stop below 10. C says continue at 5 or more.

## 5. If I am wrong
Cost: a write-up that freezes a product still missing steps that are easy to reach. That is about one round of lost gains, perhaps 5 to 15 backed steps. Nothing is broken, since no code changes.
Cheapest test: job 429's backed count per pair, read from job 430's frozen pass against the A/A floor. It costs nothing beyond jobs already planned.
