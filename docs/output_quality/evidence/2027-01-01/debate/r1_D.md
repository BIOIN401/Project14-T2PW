# Round 1, debater D: harden and write up

## 1. Position, from the records
- Three code changes in a row missed their marks and added no wrong step. Job 423: share 75.14 to 74.34, old ruler (ROUND4.md). Job 425: 3 of 4 marks no (j425_RESULT.md). Job 415: no (ROUND4.md). Job 427 found 0 wrong steps across all four pairs (j427_RESULT.md).
- What each change bought is small. Job 423 added 5 solid steps a pair. Job 425 added 9 net (6 right, 2 repeats, 1 unclear) on about 340 solid steps (j425_RESULT.md). That is 1.5 to 2.5% of the output, and the gain splits across right, repeat and unclear.
- The routes for more evidence are mostly spent. Homology backs wrong enzymes (job 405: 19 wrong of 150; job 422: 4 wrong of 7). Reactome gives 0 of 20. BioCyc cannot be read (403). j421_RESULT.md. Only the organism map is left, and it is job 429.
- The result we have is good and can be defended. Precision is 74.7 to 75.6% on the slim/loop ruler and 77.65 to 78.78% on job 424's ruler. Coverage is 155 to 160 of 183. The largest gap is 1 on the old 30 (j426 RESULT.md). The new 30 is harder: 73.0 and 72.9%, gap 4 in row 543.
- The numbers cannot be quoted yet. The scorer moved 3 backed steps for the same run in one morning (ROUND5.md job 427 note: b1 261 in j424b, 264 in j427). Job 426 scored with live KEGG requests (28 of 30 rows uncached). Job 424's ruler is not reviewed. No replay check of a saved run exists on record. A write-up today would quote figures that depend on when they were scored.
- Nothing from round 5 is merged (ROUND5.md). slim/loop at frz-7803b is the product. Harden that first.

## 2. The next job (after job 429's runs finish; no code change)
Job "freeze": prove the current result reproduces, fix one scoring pass, and write it up.
- Step A, replay. Rerun frz-7803b on b1, b2 (old 30) and w1, w2 (new 30). Each rerun uses a copy of that run's own finished model cache. Then compare solid steps row by row.
- Step B, a frozen ruler. Copy the KEGG cache to a snapshot and record its hash. Fill the missed requests once, through the machine-wide fetcher. Score the 4 originals and 4 replays in pass 1. Score them again in pass 2 with live requests off. Use slim/loop's backed.py. Record the a, b and c verdict of every step, so the share over judgable steps and the backed count come from the same pass.
- Step C, write-up. One page in docs/output_quality/evidence/. Every figure names its set, its runs, its pass and the snapshot hash. It gives known faults by row (A237 to A240) and what the ruler cannot see ("cannot" steps).
Marks, fixed now:
1. Replay: 0 live model calls on every row. The solid step set is identical in at least 28 of 30 rows per run. The total solid difference is at most 5 per run. Every row that differs is listed with its cause.
2. Ruler: backed counts in pass 1 and pass 2 are identical on all 8 scorings (difference 0), with 0 missed requests in pass 2.
3. Write-up: an Opus reviewer traces every figure to a pass-1 row file and finds none from an older rows folder.
"No": a live model call in a replay, or a run total that differs by more than 5 solid steps. Then the pipeline is not reproducible from its cache, and that fault is the next job.
Cost: 120 row replays at 0 live model calls, model spend about $0.00. Round spend is 8.23 of 9.00 (ROUND5.md arm 4), so this fits where live reruns would not. About 60 KEGG requests at most, one at a time. One Sonnet coder and one Opus review, about 1 point of weekly usage. At most 2 rows at once, and no play*.py of job 429 alive.

## 3. Prediction
- Replay (pair measure: solid steps, original against replay from the same cache). 0 live calls. At least 29 of 30 rows identical per run, and a total difference of 0 to 2 per run. This reads through the drift because the drift is model-answer drift between live runs (about 50 steps). A replay from the same cache removes it: job 423's b1 and b2 made 0 live calls and differed only where the change bit (ROUND4.md), and w2 rows 540 and 541 replayed to the same lines (j426 RESULT.md). So a difference of even 5 would stand out.
- Ruler (pair measure: backed count, pass 1 against pass 2). Difference 0 on all 8. On the slim/loop ruler: b1 254 of 340 and b2 260 of 344, each within 3. w1 203 of 278 and w2 199 of 273, each within 3. Pieces 39, 36, 51, 48 and largest gap 1, 1, 4, 4 unchanged. Both passes score every run together after all runs finish, as Angad's same-pass rule asks.

## 4. What would change my mind
- Job 429, either set: if backed steps rise by 10 or more a pair, with 0 wrong by record and no new piece, the marginal job is not cheap. Then I would back C's next species step before any freeze. 10 is about twice what jobs 423 and 425 bought.
- If Angad takes job 427's mark and 425 passes it, I would merge a reviewed change before the freeze. Under that mark 425's backed count is 265 against 264 and 273 against 271 (j427_RESULT.md). But its pieces mark still fails (37.5 to 38.5), so I expect it not to pass.
- If the replay fails mark 1, I do not give up D. It would mean the output itself cannot yet be defended, which is D's point, but the job would become a fix and not a write-up.

## 5. Under each version of the mark (not ruling)
- (i) As written, share not below base: 423, 424-based readings and 425 all fail (ROUND5.md). The freeze candidate is slim/loop as it stands. Job 429 can still pass if its new solid steps pass parts a, b and c, because then the share rises. If 429 passes and is reviewed, merge it, then freeze. If it fails, freeze without it.
- (ii) Job 427's version: 423b fails on count (268 against 271), and 425 passes precision but fails pieces. So round 5 still merges nothing. The freeze reports the count, the share over judgable steps and the 1-point reading from the same pass 1. The write-up is then correct under whichever mark Angad picks.

## 6. The strongest case against D
The product is fragmented: 435 compounds per run sit only in dashed steps (ROUND4.md job 416), the title is made solid in only 16 of 30 rows, and pieces run 36 to 51. A write-up freezes a tool that often cannot draw one connected pathway. Also, "three failures" is partly the ruler: job 427 shows the round-5 changes added right steps and no wrong ones. The case for stopping rests on a mark that Angad has not yet ruled on.
