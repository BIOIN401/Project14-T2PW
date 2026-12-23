# Review of job 91 (BACKED and COVERED), head e398c6be

**APPROVE WITH CONDITIONS** (1 to 4 before merge). The numbers are real and the script is usable. Part c is too harsh and an outage can lower the score silently.

Checked: all four sets rerun, totals and every step verdict identical to the record (4 to 8 s each, cached). One row fetched afresh gave the same score (75 s).
Unit tests 405 on the branch, 419 on the merge with slim/loop (clean, no shared file), 0 survivors. Lines: t2pw_slim +0 -0, tests +475 -0. Hold rows not opened.

## My reading: 24 unseen solid steps, seed 4127, 12 rows, 6 per set, written before the script's verdicts
| part | agree | where not |
|---|---|---|
| a real reaction | 24/24 | |
| b species | 24/24 | |
| c belongs | 22/24 | one wrong pass (PABA branch in enterobactin), one wrong fail (amylosucrase in starch and sucrose) |
| backed | 23/24 | script 19, me 18 |
KEGG, Rhea and UniProt answered for all 24. No Reactome-cited step was drawn, so Reactome was not read. With the coder's 20 unseen steps: 39 of 44 agree.
Second reading, not blind: 24 of the 209 steps that only c fails (seed 5531). 16 fails right, 8 wrong. So c hides about 70 real steps, and BACKED reads about 3.5 points low.

## Conditions
1. HIGH, backed.py:294. c fails real steps whose compound has only a paper name (Kdo-8-P, sialic acid 9-phosphate, MIT + DIT to T3). Part a calls this "cannot"; c calls it "fail".
   Fix, one line: "cannot" when a main compound outside the reference has no KEGG or ChEBI id. Measured: c fails 402 to 199, BACKED unchanged. Of my 24, 6 of 8 wrong fails and 2 of 16 right ones move.
2. HIGH, backed.py:266 and 332. The record says an outage stops the run. Not so for gene lookups: with them cut off, the row fell from 16/22 to 15/22, exit 0, no warning. Line 266 hides a failed record read the same way (read in code, not run).
   Fix: delete both catches and let the error stop the run.
3. MEDIUM, backed.py:137. The Rhea query leaves out ids already read, so its cache key depends on the rows scored before. Scoring set32 and pb36 in one command missed the cache and died on HTTP 522, though each alone is cached. Fix: ask for all the row's Rhea ids.
4. MEDIUM, backed.py:369 and 377. Fast-set rows (p_1) get no gold: COVERED 0/0, no warning. A hold row named p_<n>, or any hold row when --map is given, is scored and printed without --hold (shown with a tune row marked hold in a test map). Fix: strip "p_", always read the pb36 map.

## Other findings
5. MEDIUM, disclose. c leans on the PathBank gold. Without it BACKED falls from 1447 to 1271, fresh24 from 159 to 82. So BACKED is partly PathBank match, and rows with and without gold do not compare.
6. MEDIUM, disclose. The percent rises when steps are dashed. Always give the count too: a higher percent with a lower count is not a win.
7. LOW, backed.py:20. "No connected part of the run's own graph" is not strictly true: the bridge uses the run's own steps. It decides 41 of 1551 c passes.
8. LOW. 101 of 2015 solid steps repeat another in their row by name, either direction, and count twice.
9. LOW. Two pb36 known steps are held only by hidden summary steps, which BACKED leaves out.
10. LOW. The file is at 400 lines. Can go: the KEGG ortholog branch (decides 4 steps) and --golds.

## Answers
- **Is c independent of build/scope.py?** Yes in code and result. Scope dashes 16 of these steps: c fails 14, passes 1, cannot judge 1. c fails 388 that scope keeps. They share KEGG and Reactome as sources. Scope moves BACKED from 1447/2015 to 1446/1999.
- **COVERED** is "found" under a new name: 215/289, 448/672, 96/277 and 110/300 equal fastscore.py and pbscore.py. The headline never counts a dashed step; the second number does (999 against 869). 77 of the 965 solid steps that match gold are not backed.
- **--hold** prints one total line and writes no detail file (tested with a tune row marked hold).
- **Smallest BACKED change worth trusting:** same rows only. 2 points on set32 or pb36, 3 on fresh24 or dev24, 1 on all four (about 20 steps). Below that, read the changed steps.
  This is a judgement from 5 errors in 44 readings and the 25 to 30 steps that changed from ck69 to ck72 (script noise about 3 steps). Two runs of the same code were not compared: no saved pair found. As an absolute figure BACKED is good to about 5 points.

For the product owner: may BACKED use the PathBank gold as proof that a step belongs (finding 5)?
