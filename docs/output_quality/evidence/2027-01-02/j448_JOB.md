# Job 448: round 6 combined, cache-replay pairs

Written 2027-01-02 before any run. Branch slim/fetch-j448 (worktree C:/t/slimfetch/wtudp2, frozen for the runs), commit 29df34aa:
origin/slim/loop 669511fa plus approved jobs 438 (with its fix), 439, 440, 441, 442, 443, 444, 445 and 446. Unit tests: 858 passed.
Question: do the round 6 database-query fixes (C:/t/slimfetch/hand/RESULT.md faults) find more real steps without adding wrong ones?

## Runs (STANDARD.md, "How every comparison is measured")
- Old 30 set (well.txt + 401, 403, 408, 411, 412), runner j423 (std423p.sh, row423.sh, play423.py):
  - fix arms gemma@f1 and gemma@f2, code j448, on copies of the gemma@b1 and gemma@b2 model caches;
  - base arms gemma@g1 and gemma@g2, code origin/slim/loop 669511fa (worktree C:/t/slimfetch/wtrhec, detached; frz-7803b differs by 6 code files so is not used), on copies of f1's and f2's finished caches.
- New 30 set (well2.txt, 526 to 555), runner j426 (std426.sh, row426.sh, play426.py):
  - fix arms gemma@f3 and gemma@f4 on copies of gemma@w1 and gemma@w2;
  - base arms gemma@g3 and gemma@g4 on copies of f3's and f4's finished caches.
- A pair whose base made any live model call is not read. Hold rows (C:/t/fast/hold10.txt) are not in either set.
- Spend: CAP 9.00 in row423.sh/row426.sh (Angad's limit 10); 8.35 spent before this job.

## Pass marks (fixed now, not changed after a result)
Each on all 4 pairs, each pair reported on its own, sets apart.
1. Precision: no added solid step whose own record shows it wrong (another reaction, direction, organism or pathway). The backed count of f may not fall below g's on the same pair, unless every backed step lost is named with a reason from its record. Share over judgeable steps, with the unjudgeable count beside it.
2. Connectivity: no new break in the main route (pieces and title molecule made) on any pair.
3. Gaps: largest gap and the number of gaps over two (against the KEGG key) may not rise on any pair.
Coverage (KEGG answer steps found) is reported, not marked. Every gained and lost solid step is labelled from a record: right, real but another pathway, a repeat, wrong or unclear.
All three pass: merge slim/fetch-j448 into slim/loop. Any fails: name the job behind each failing step and merge only the jobs not implicated, after a second pair run on that subset.

## Scoring
j413/score.py (backed share + unjudgeable), j414/gap.py, C:/t/r4/kscore.py, j423/diff423.py (j426 score426/gap426/kscore426 for the new set). Score f and g in the same scoring pass, from the same frozen KEGG answers; record the hash.

## Amendment (2027-01-02, before any score)
Round 1 (arms f1-f4, branch with 440) was stopped by HOLD files after row 501: gemma@f1 solid 16/47 against base gemma@h1 36/47 on the same cache. Job 440's solid gate dashed the AraCyc beta-oxidation steps (no ids on intermediates; EC rule hits consecutive cycle rounds). 440 went back to its coder (round 7).
Round 2: branch slim/fetch-j448b (cd8a01b3) = slim/loop + 438 fix, 439, 441, 442, 443, 444, 445, 446, without 440; unit tests 850 passed. Arms f5/g5, f6/g6 (old set, from b1, b2) and f7/g7, f8/g8 (new set, from w1, w2). Same pass marks. 440 gets its own pair check once fixed.

## Job 440 pair check (written before its runs)
440 approved at da8b0424 (round 7). Branch slim/fetch-j448c (398b46c7) = j448b + 440, 858 tests, worktree wtfix. Pairs: fix FIX=wtfix, base BASE=wtudp2 (j448b), arms f9/g9, f10/g10 (old set, from b1, b2) and f11/g11, f12/g12 (new set, from w1, w2). Same three marks, read on 440's own pairs.

## Final pair run (written before its runs, 2027-01-02)
Round 2 old-set scoring (RESULT_old.md, review j448rev/VERDICT_old.md): marks 1 to 3 pass on pairs 5 and 6; flag 1 (503 r7 RHEA:61248) fixed by 442 part D (5ccaa3e9, approved). Pairs 7/8 and 440-alone pairs 9/10 were held when superseded.
Final branch slim/fetch-j448d (c9516d46) = slim/loop 669511fa + all nine approved jobs (438 fix 54dd2bf7 via 439, 439, 440 da8b0424, 441 1086a733, 442 5ccaa3e9, 443 2f8d3010, 444 5b89004e, 445 dad633c7, 446 10dbacc9); 859 unit tests pass; worktree wtloc3.
Pairs: FIX=wtloc3, BASE=wtrhec (slim/loop). Arms f13/g13, f14/g14 (old, from b1, b2), f15/g15, f16/g16 (new, from w1, w2). Same three marks. This is the run that decides the merge.

## Subset pair run (written before its runs, 2027-01-02)
Final branch j448d failed marks 1 and 2 (RESULT_final_old.md, RESULT_final_new.md). No-440 pair 7 (RESULT_subset_new.md) still failed on 530 r9 (442 pair fit, maybe 443 ids) and 543 (438/439 module). Implicated: 438/439, 440, 442. Not implicated so far: 441, 443, 444, 445, 446.
Subset branch slim/fetch-j448e (cd211829) = slim/loop + 441, 443, 444, 445, 446; 834 tests; worktree wtoa429. Pairs FIX=wtoa429, BASE=wtrhec, arms f17/g17, f18/g18 (old, from b1, b2), f19/g19, f20/g20 (new, from w1, w2). CAP 9.50. Same three marks; merge this subset only if all pass on all four pairs.

## Amendment: subset pair run 2 (02:35 local, 2027-01-02)
Branch slim/fetch-j448f (ecfd9e2c) = 448e + 441 part C (575671cd), 836 unit tests pass. FIX=C:/t/slimfetch/wtoa429, BASE=wtrhec (slim/loop 669511fa).
Pairs: 21, 22 old set (from b1, b2); 23, 24 new set (from w1, w2). Marks unchanged: the three STANDARD marks on every pair, sets reported apart.
Spend: Angad allows spending as needed (relayed 08:30Z); CAP=30.00 is only a runaway guard. Spend before launch 9.03.
Arms 17-20 (448e, unrepaired 441) do not count.

## Amendment: candidate 2 (02:50 local)
Branch slim/fetch-j448g (a7ee0073) = 448f + 438 + 439 + 449 + 442 part D; 855 tests pass. Pairs 25, 26 old (b1, b2) and 27, 28 new (w1, w2), FIX=C:/t/slimfetch/wtj448g, BASE=wtrhec, after pairs 21-24. Same marks. Known model-path risks from pairs 13-15 (530 r9, 403 r6, 543 r4) are counted as failures if they recur; no mark is relaxed.
