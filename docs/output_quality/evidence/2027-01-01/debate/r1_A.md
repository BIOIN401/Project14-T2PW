# Round 1, debater A: MEASURE FIRST

## 1. Position, from the records
- The ruler moves more than the changes it judges. The same run scored in two passes hours apart read 3 backed steps apart: b1 261 (j424b_RESULT) against 264 (j427_RESULT), k1 264 against 267. On 340 solid steps that is 0.88 points.
- Every pair delta that failed a mark in round 5 is smaller than that: 423 re-read -0.02 and -0.42 (j424b_RESULT), 425 -0.61 and -0.56, 423a -0.03 (j427_RESULT). Backed count gains were +1 and +2 (j425_RESULT: 254 to 255, 260 to 262). The ruler's own movement (3) is as large as the effects.
- "Cannot" is never backed, and much of it is only an uncached answer. Job 424 found 6 to 10 steps per run "missed" for lack of a KEGG answer (j424_RESULT). Job 426's scorer found 28 of 30 rows uncached and fetched live while scoring (j426 RESULT.md). So what counts as backed depends on what happened to be fetched before.
- Known scorer faults sit on right steps: 411 r27 fails part b on EC 2.7.8.2 against genes filed under 2.7.8.1; 525 r9 fails part c; 518 R11665 stays cannot for want of one compound-to-reaction answer (j427_RESULT, j424b_RESULT). The ortholog route (job 424, A239) is built but unreviewed, so slim/loop still scores with the old part b.
- The share mark falls on right additions. No added step was wrong in 4 pairs; taking out the unbacked right additions puts 425a at 77.71 against 77.65 and 425b at 78.90 against 78.78 (j427_RESULT, j427_cat.out).
- No one has measured the pair design's own noise. Pairs remove the 50-step live drift (j425: 28 and 26 of 30 rows identical, the rest where the change bit), but there is no A/A pair: slim/loop against itself on a copied cache, scored in one pass. Without it, "not below base" has no floor to read against.
- So three code jobs in a row (423, 425, and 423 re-read) were decided inside the ruler's noise. Job 429 will be read the same way unless the ruler is fixed first.

## 2. The job I propose: job 430, freeze the ruler and measure its floor
Changes: no pipeline code, no scorer logic (job 424 stays with Angad). Scratch scripts only, reusing j424b fetch.py and j413 score.py.
a. List every KEGG answer the scorer asks for on all runs to be compared (old b1 b2, new w1 w2, job 427's 8 runs, job 429's pair runs when done). Fetch the missing ones once, one at a time, through the machine-wide limit. Copy the KEGG cache to a frozen snapshot.
b. Score every run offline from the snapshot, in one process. Then score again in a second pass. Report every reading side by side: share as written, backed count, share over judgable steps, backed steps lost with a reason.
c. A/A null pairs: slim/loop code (frz-7803b) replayed on copies of the finished caches of b1, b2 (old 30) and w1, w2 (new 30), scored against the originals in the frozen pass. Sets reported apart.
Marks, fixed now:
1. The two frozen passes agree on every row of every run (0 differences).
2. Uncached misses in the frozen passes: 0.
3. A/A null, each pair: solid steps identical in at least 29 of 30 rows, backed count within 1, share within 0.3 points. If this fails, the pair design itself is noisy, and that is the finding.
Cost: 4 replay runs at 0 live model calls (the base in j425 made 0), so about 0.00 to 0.02 of spend. KEGG requests: my estimate is under 150, all through the limit. No new worktree. It shares no files with job 429, so it runs beside it; only step (b)'s last pass waits for 429's runs.

## 3. Prediction
- Passes: frozen pass 1 and pass 2 identical, 0 rows differ.
- Filling the missing answers raises backed counts by 0 to 5 per run on the old 30, on both sides of every pair alike.
- A/A null: 0 or 1 rows differ per pair, backed count difference 0 or 1, share within 0.3 points. New-set w2 may show 1 row off (rows 538 to 542 are not fresh, j426 RESULT.md).
- Job 427's four pairs re-read frozen: each delta within 0.2 points of -0.03, -0.42, -0.61, -0.56, since job 427 was already one pass.
- Job 429 on the old 30, read frozen: 3 to 12 solid steps gained per pair, 0 wrong, backed count up 3 to 10, share change between -0.3 and +0.6. The pair measure I would read is the backed count difference per pair against the A/A floor.
Why readable: the A/A runs and every pair replay from one model cache, so the 50-step live drift never enters. The frozen snapshot makes the same-scoring-pass rule hold by construction, even across days: every number comes from one cache state.

## 4. What would change my mind
- If the A/A null and the two frozen passes show 0 difference AND the frozen backed counts match job 427's rows exactly, the ruler was never the problem within one pass. Then the same-pass rule is enough and I move to B or C.
- If job 429's two old-set pairs both move the share by more than 0.9 points the same way (above the 0.88 the ruler moved), its verdict stands without a freeze, and I would not hold it back.
- If filling the missing answers changes no "cannot" to pass on any run, the cache holes do not matter.

## 5. Under each version of the mark (I do not rule on it)
- (i) As written, share not below base: the freeze matters most here, because the deltas that decide are 0.03 to 0.61. I would re-read 423, 425 and 429 on the frozen ruler and report any pair inside the A/A floor as such, beside the pass or fail.
- (ii) Job 427's version, no added step wrong and backed count not below base: still needs the freeze, because count gains were +1 to +3 and the ruler moved 3. Job 430's A/A result would also give the "about 1 point" tolerance a measured value instead of a guess.

## 6. The strongest case against me
The same-pass rule already forbids the cross-pass comparison that moved by 3, and job 427 judged precision by labels from records, which do not depend on the cache: 0 wrong in 4 pairs. A freeze job finds no real step of any pathway, and job 429 already scores its pairs in one pass. The real bottleneck may be the loop or species evidence, and a round spent on the ruler may only confirm it was good enough.
