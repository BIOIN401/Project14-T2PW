# Round 2, debater A (measure first)

## 1. The other three, checked against the records
B (fix the loop).
- Weakest: "without this fix, job 429's gains can cost right steps elsewhere." The fix does not stop that loss in the one case B cites. With job 425's rule on job 423's code, row 501's six halves did not come back in 2 of 2 runs: the model asked GO and Rhea, never KEGG (j425_RESULT, saved case). The fix protects against empty answers, not against the model looking elsewhere.
- B's new-set headroom is thinner than it reads. I reran B's grep: dry stops w1 531, 536; w2 527, 541, 546, 547, 553. Of the five w2 rows, 527 and 546 are repeats of earlier sets (j426rev/VERDICT.md) and 541 is a cache replay after the duplicate runner (j426 RESULT.md). On clean, fresh rows that leaves 2 per run.
- I accept: job 425 added 0 wrong steps and its backed count rose in both pairs on one ruler (264 to 265, 271 to 273; j427_RESULT). B's two-pass scoring is the same idea as my frozen pass.
C (species evidence).
- Weakest: "passes the scorer's record and species parts by construction." Not so. Part c can still fail (525 r9, c fail; j427_RESULT). Part b tests the gene by EC, not by the KO the client uses, and EC filing can disagree (411 r27, 2.7.8.2 against genes under 2.7.8.1). So the ruler can still mark job 429's right steps down.
- C's group C figure (104 per run) does not match ROUND4's recount of job 417 (114 and 117, firm 108 and 108, job 423 section). It does not change C's conclusion.
- C's census is cache only and counts a miss as "cannot". Job 424 found 6 to 10 misses per run on the old 30. Read from a filled, frozen snapshot, the census gets fewer false "cannot" steps at no extra cost.
- I accept: the stop rule (at least 5 more backed steps per pair, above the 3-step wobble) and the census at 0 spend.
D (harden and write up).
- Weakest: "three code changes in a row missed their marks" as a reason to stop. Job 427 shows the round-5 misses came through the ruler, not through wrong steps (0 wrong in 4 pairs). D says this in its own section 6. Also a write-up now would quote "the new set is harder", which rests on 30 rows of which 7 are repeats (BRIEF late fact).
- I accept almost all of D's steps A and B. They are my job 430: replay from the same cache, a snapshot filled once, two passes, a, b and c verdicts kept per step. D adds a snapshot hash and a per-row cause for every difference. I take both.

## 2. Revised proposal: an order of jobs
1. Job 429 runs as fixed. Its marks and its one-pass scoring stay as written.
2. Job 430 = A and D merged, no pipeline code, starting after 429's runs finish:
   a. Fill every missing scorer KEGG answer once, through the machine-wide limit. Snapshot the cache, record its hash.
   b. Replay frz-7803b on copies of the finished caches of b1, b2, w1, w2 (the A/A pair).
   c. Score in one process from the snapshot, with live requests off, twice: the 4 originals, 4 replays, job 427's 8 runs, job 429's pair runs. Report the share as written, the backed count, the share over judgable steps, and every backed step lost with a reason. The old 30, the clean 23 and the 7 repeat rows are reported apart.
   d. C's census, read from the same snapshot (0 spend).
   Marks, fixed now: (1) pass 1 and pass 2 agree on every row, 0 misses in pass 2. (2) A/A: 0 live model calls, at least 28 of 30 rows identical per run, total solid difference at most 5 per run, backed count within 1 per pair. (3) Job 429's verdict is re-read frozen and put beside its own, never in place of it.
   Cost: 120 row replays at 0 live model calls, about 0.00 to 0.02 of spend. About 60 to 150 KEGG requests. One Sonnet coder, one Opus review. It fits the 0.77 left (ROUND5 arm 4: 8.23 used) after job 429.
   Drift and pass: every comparison is a replay or a pair from one model cache, so the 50-step live drift never enters. One snapshot makes every number one scoring pass by construction.
3. Then one of these, decided by 430's frozen numbers. A loss in 429's pairs like 423b's (an earlier stop, right steps lost): B's job, run on the old 30 and clean 23 only. The census finds a group of at least 10 with a qualifying route: C's build. Neither: D's write-up, under whichever mark Angad picks.

## 3. Ranking of the round-1 proposals as the next job
1. A: the only one that re-reads job 429 and job 427's pairs on a ruler that does not move. 429 is the next decision.
2. D: nearly the same job, but its write-up should wait for the mark ruling and for the 23-or-30 ruling.
3. C: 0 spend with a clear stop rule, but it reads a cache with holes and adds no number to 429's verdict.
4. B: 120 runs for about 0.1 right step a row (j425: 6 right over 60 rows). Its fix did not restore the case it cites, and 3 of its 5 w2 stop rows are repeats or non-fresh.

## 4. Consensus I would accept, and what still splits us
I would accept: job 429 as fixed, then the A+D freeze with C's census inside it, then B, C or D chosen by the frozen numbers under the rules in 2.3. One question splits us. Should the next spend be on the ruler (A, D), or go straight to the pipeline after 429 (B, C)? Job 430's A/A result answers it. If the ruler is stable, that is settled in B's and C's favour.

## 5. If I am wrong
The cost: one coder slot, one Opus review, about 0.02 of spend, and a delay to job 431 of about one job. The snapshot and the reproducibility record are still what D needs for the write-up, so little is wasted.
Cheapest test, 0 spend: replay b1 alone (30 rows, 0 live model calls) and score b1 and its replay in one cache-only pass. If all 30 rows match and the backed count is equal, drop the A/A part and keep only fill-and-freeze.
