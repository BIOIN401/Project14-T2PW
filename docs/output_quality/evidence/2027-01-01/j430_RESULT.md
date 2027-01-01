# Job 430: the measurement fixed (scorer code and one rescore, no pipeline change)
Branch slim/fetch-j430 (worktree wt423), commits 0cecd5f1, ccd739f8, 3cde8d39 (code only). Usage reading at start and end: 5% of the week (no pipeline run, no model call).
Lines, tests/set: backed.py +8 -63, new backed_pass.py +235; tests/unit: new test_backed_pass.py +67. t2pw_slim: 0. backed.py is 322 lines.
No ERRORS.md row: the brief gives no number and names only tests/set.

## Cause (three faults, all measurement)
1. backed.py `line` printed BACKED over all solid steps and called the unjudgeable ones "cannot tell" at the end. Now `line` (moved to backed_pass.py so any tree's backed.py prints it the same way) prints
   `BACKED backed/judgeable (share), unjudgeable N, solid N; failed a, b, c`. Both figures or neither. Judgeable = solid minus tally()["cannot"] (no fail and some cannot).
2. backed.py main built `fetcher(cache, UrllibFetcher(...))`: a cache miss went live. Job 426's scorer asked live because 28 of 30 rows were uncached.
3. Comparisons were made by hand on separate scorer runs. backed_pass.py `--pair BASE FIX` prints the pair from one pass.

## What was built (slim/tests/set/backed_pass.py, backed.py main delegates to it)
- `--prefetch`: pass 1 over every batch with the slim fetcher (machine-wide KEGG limit), then the scored pass on the same cache with live requests off.
- `--frozen DIR`: scored pass only, on DIR/http. The fetcher behind it (`Offline`) never sends a request; a miss is recorded as a url and counted on its row ("missed N"), never a silent "cannot". A row whose answer is absent is printed "NOT SCORED, missed N" (shown on an empty cache: 6 missed, "NOT A GOOD PASS").
- `Frozen` cache: read only (put does nothing), hash of every answer read (sorted request key + sha1 of answer), per row and in all. A fixed day is used so an old stored "not found" never expires: the pass cannot depend on the date.
- `--pair BASE FIX`: both summary lines, backed change, live model calls of each run (from summary.json llm.use.live_calls; base live > 0 prints "NOT A CACHE-REPLAY PAIR"), every backed step lost (or demoted) , every unbacked step lost, every solid step added, every step newly backed. Steps are matched by compound sides (either direction) and cited records, then sides alone, then a shared record: a renamed compound does not read as a loss.
- `--only ROW,ROW` for sets apart. `cli(B, argv)` takes the backed module, so job 424's backed.py (wt405, read only) is scored by the same pass through C:/t/slimfetch/j430/drive405.py.
- Unit tests: 6 on literal inputs or real Cache/CachedFetcher objects in tmp (summary line, frozen cache and miss, old not-found stays an answer, step matching, pair with live base, unbacked loss). tests/unit in full: 811 passed, 0 survivors.

## Marks
1. Unjudgeable beside every share: unit test plus every output below. PASS.
2. Scored pass: 0 live requests (Offline inner), 0 missed answers on all 12 runs with each scorer. Pass 1 and pass 2 agree on every row (cmp of row lines, ALL lines, pairs: identical), and both equal the scored pass that followed the prefetch (same row lines and hashes). PASS.
3. tests/unit 811 passed, FINAL SURVIVING COUNT 0. PASS.

Scripts/outputs (C:/t/slimfetch/j430/): final.sh (runs everything), pre_loop.out and pre_405.out (prefetch: 9 and 6 live requests, 12938 and 13221 cache hits), loop1.out loop2.out s405_1.out s405_2.out (frozen passes, pairs at the end), loop_old30/new_clean23/new_repeat7 .out and s405_* (sets apart), det_*.json (every step verdict), diff424.py / diff424.out (scorer differences).
Frozen copy: C:/t/slimfetch/j430/frozen/http (whole cache copy, 194553 files, taken after both prefetches, unchanged after all passes). Answer hash, loop scorer: ecd7606787d70f0b (1337 answers). Answer hash, job 424's scorer: 91cb1a640e1f3d13 (1373 answers).

## Numbers (frozen pass; share = backed / judgeable, then unjudgeable, then solid)
Old set, job 423 and 425 runs. L = slim/loop scorer, 424 = job 424's scorer.
| run | L backed/judgeable | L unjud | solid | 424 backed/judgeable | 424 unjud |
|---|---|---|---|---|---|
| b1 | 254/305 (83%) | 35 | 340 | 264/315 (84%) | 25 |
| k1 | 255/306 (83%) | 38 | 344 | 268/319 (84%) | 25 |
| b2 | 260/302 (86%) | 42 | 344 | 271/313 (87%) | 31 |
| k2 | 255/297 (86%) | 45 | 342 | 269/311 (86%) | 31 |
| b425a | 254/305 (83%) | 35 | 340 | 264/315 (84%) | 25 |
| f425a | 255/307 (83%) | 37 | 344 | 265/317 (84%) | 27 |
| b425b | 260/302 (86%) | 42 | 344 | 271/313 (87%) | 31 |
| f425b | 262/305 (86%) | 44 | 349 | 273/316 (86%) | 33 |
Job 424 other runs, 37 rows each (old 30 rows apart in brackets): o1 L 281/332 (85%) unjud 57 solid 389 [old30 253/300 (84%) unjud 37 solid 337]; 424 291/342 (85%) unjud 47 [263/310 (85%) unjud 27]. o2 L 282/332 (85%) unjud 48 solid 380 [254/297 (86%) unjud 34 solid 331]; 424 293/343 (85%) unjud 37 [265/308 (86%) unjud 23].
New set (job 426), 30 rows: w1 L 203/248 (82%) unjud 30 solid 278; 424 208/253 (82%) unjud 25. w2 L 199/240 (83%) unjud 33 solid 273; 424 204/245 (83%) unjud 28.
New set clean 23: w1 L 152/183 (83%) unjud 26 solid 209; 424 157/188 (84%) unjud 21. w2 L 149/181 (82%) unjud 27 solid 208; 424 154/186 (83%) unjud 22.
New set repeat 7 (526 527 529 535 537 546 554): w1 both scorers 51/65 (78%) unjud 4 solid 69. w2 both 50/59 (85%) unjud 6 solid 65.
Sets are never averaged. Part fails, new set w1: a 1, b 5, c 43 (b1: a 4, b 13, c 36): the new set fails part c more often.
Old measurement for comparison: job 427 read b1 264/340, job 424b 3 backed apart: those are the 424-scorer figures above on unchanged runs, now a fixed pass.

## Pairs (same pass, both scorers; base live model calls 0 in all four: true cache-replay pairs; fix live calls 152, 171, 22, 31)
| pair | L backed base to fix | 424 backed base to fix | solid |
|---|---|---|---|
| 423a b1 to k1 | 254 to 255 (+1) | 264 to 268 (+4) | 340 to 344 |
| 423b b2 to k2 | 260 to 255 (-5) | 271 to 269 (-2) | 344 to 342 |
| 425a | 254 to 255 (+1) | 264 to 265 (+1) | 340 to 344 |
| 425b | 260 to 262 (+2) | 271 to 273 (+2) | 344 to 349 |

### Every solid step added or lost (labels reuse j427/RESULT.md where that run and step exist; others from the record read here)
| pair | step | verdict L / 424 | label |
|---|---|---|---|
| 423a,b | 501 R07887 OPC8-CoA ligase, ppp | backed both | right |
| 423a | 501 R05759 jasmonic acid to methyl jasmonate, ppf | not backed (c fail) | unclear. j427 wrote "real but another pathway". Its own KEGG record lists rn00592, the map that holds the JA steps, so the record does not show another pathway. This is the one added step a ruling could flip |
| 423a,b | 518 R11665, R11670, R11672 (prodigiosin) | L: b cannot, 424: backed | right (own KEGG reaction, smw gene of its KO, 424 scorer) |
| 423a | 501 base r53 OPC4-CoA + acetyl-CoA, LOST, never backed | f p p | unclear (reverse of a thiolase step) |
| 423b | 501 R07889 R07890 R07893 R07894 R07897 R07898, LOST, each backed ppp | backed in base, absent in fix | right steps lost: the fix run's loop stopped early (job 425 is the arm for it) |
| 425a | 401 L-glutamate to L-glutamine (RHEA:16169), L-glutamine to L-glutamate (RHEA:15889), ppc | not backed | right (c cannot) |
| 425a | 525 G6P to gluconolactone 6P (R00835), ppp | backed | a repeat of r6 (j427) |
| 425a | 525 D-gluconate to 6-phosphogluconate (RHEA:19433), ppf | not backed | right |
| 425b | 411 CDP-choline + DAG to PC (R01321), pfp | not backed | right, scorer mismatch (EC 2.7.8.2 against genes filed under 2.7.8.1) |
| 425b | 504 phylloquinone to phylloquinol (R03816), ppp | backed | unclear (redox of the finished product) |
| 425b | 513 three glycogen steps (RHEA:18549, 23360, 56560) | not backed | two right, one a repeat of r12 (j427) |
| 425b | 525 alpha to beta G6P (RHEA:16249), ppp | backed | right |
No added step is wrong by its own record. No step was made solid, demoted or removed by the scorer change: the scorer does not alter a run.

## Job 424's scorer against the loop scorer, frozen (diff424.out)
133 step rows differ over the 12 runs. Every one is part b cannot to pass (part a and c unchanged): the ortholog route finds a gene of the species for a KO of the step's own KEGG reaction. No step goes from pass to fail or cannot. Steps: 502 coniferaldehyde and coniferyl alcohol 5-hydroxylation (ath AT4G36220), 503 R08754/5/6 (ath AT1G74470), 515 R10476/7/9/81 (afv), 516 R09805 (hel HELO_3662), 518 R11661/5/7/8/70/72 and R11662 (smw), 539 R11119 (cvi), 540 R11568/9 (pae PA1899), 541 R13275 (mtu), 550 R11105 (pfl). Label: right by record for the step whose own KEGG reaction is named; 516 r9 (aspartate-semialdehyde to aspartate) rests on a paper step the paper calls proposed: unclear.

## The answer per job (precision conditions of STANDARD.md, frozen pass; connectivity and gap marks not touched, earlier figures stand)
Conditions: (1) no added step wrong by its own record; (2) backed count not below base on the same pair unless each lost step is named with a reason; (3) share over judgeable with unjudgeable beside it (a reporting rule, no threshold).
- Job 423: pair a passes (+1 L, +4 424). Pair b FAILS condition 2: backed 260 to 255 (L), 271 to 269 (424). Six named steps (501 R07889 R07890 R07893 R07894 R07897 R07898) are lost; the reason is that the fix run stopped its loop early and dropped right steps. That is the fault, not an excuse, so I read it as a fail. Condition 1 holds on both pairs (R05759 unclear, none wrong). Pair b also lowers the share only through the 6 lost steps.
- Job 425: PASSES conditions 1 and 2 on both pairs (+1 and +2 backed on both scorers, no wrong added step; the unbacked additions are right, repeats or unclear). Shares 83.3 to 83.1 (a) and 86.1 to 85.9 (b) on L over judgeable, with unjudgeable 35 to 37 and 42 to 44. Its earlier connectivity miss (pieces 37.5 to 38.5) stands.
- Job 424: not a pipeline change; the ruler change backs 133 step rows and loses none. Conditions 1 and 2 hold (count up everywhere, none lost, none wrong). PASSES. Note it has 10 to 14 fewer unjudgeable steps per run and is not in slim/loop yet.
- Job 426: a set, not a change. The pair conditions do not apply. Figures: w1 82% and w2 83% judgeable share against b1 83% and b2 86% (L), 82/83 against 84/87 (424); new set part c fails 43 and 38 against 36 and 30. The new set is 1 to 3 points lower than the old one, as the earlier note said (harder). Clean 23 is 82 to 83%, repeat 7 is 78 and 85%: the repeat rows are not what lowers it. Unjudgeable on the new set: 30 and 33 of 278 and 273.

## Not checked / assumed / fits only
- Not checked: the KO-to-gene matches of the 133 differing steps beyond reading the gene id the scorer printed; labels for steps first seen in 425/423 are taken from j427 and re-read only where the table says so. Hold rows not touched.
- Assumed: a cache copy of the whole http folder is the frozen state; prefetch was run by both scorers first, so 0 missed means the cache holds every answer both ask. Job 424's scorer run through my driver with the branch wt405 as it stood (tests/set/backed.py, one commit ahead of loop).
- Fits only: rows 4xx/5xx of these 12 runs. Rows of pb36, fresh24 and dev24 were not run (gold present only for those).

## Review fixes (j430rev conditions)
1. Dropped the per-row and per-batch answer hashes (the memoised records made a later row read fewer answers, so they depended on row order). Kept the pass-end hash, a union over the batches given, so it does not depend on order. The same hash is therefore only comparable for the same batch list: b2 + k2 alone gives 871dc5b567c52f1a; the 12-batch hash ecd76... / 91cb1... above stands.
2. `pair_report(..., steps=False)` under `--hold`: totals only (both summary lines, backed and solid counts, live calls), no row or step line. Unit test on literal steps.
Check: tests/unit 812 passed, 0 survivors; frozen pass on gemma@b2 and gemma@k2 with --pair: ALL lines identical to before minus the batch hash (260/302 unjud 42; 255/297 unjud 45), pair 260 to 255, 6 lost backed steps, missed 0.
- Under --prefetch --hold the per-row "prefetch <row>: error" line is gone; a count of failed rows is in the PREFETCH done line. All other row-level prints already go through say() (silent under --hold). tests/unit 812 passed.
