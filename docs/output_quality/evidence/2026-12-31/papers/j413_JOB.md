# Job 413: score step 4 of job 412 (measurement). Written 2026-12-31, after the runs and before any scoring
Runs (148, all finished, money stop not reached): `C:/t/r4/out/gemma@o1`, `gemma@o2` (today's code, tree C:/t/frz-e3dc) and `gemma@n1`, `gemma@n2` (the checker, tree C:/t/frz-b058, commit b05889a6), each run with its own empty model cache.
Rows: the 30 standard rows (`C:/t/r4/well.txt` plus 401 403 408 411 412), and the 12 obscure rows of `C:/t/r4/set.txt` (401 to 413 without 405; 401 403 408 411 412 are in both sets). Failed: 401 in o1, o2, n1 (all three), 409 in o1.
Brief with the marks, fixed before the runs: `C:/t/slimfetch/j412/JOB.md`, "Step 4". Measure only, no change to any tree, no commit, no model call.

## Score
With `slim/tests/set/backed.py` of tree C:/t/frz-b058 (the scorer is the same file on both trees: check), `--detail <file>`, once per run folder and per set. KEGG: cached answers only (C:/t/slimfetch/COMMON_LOOP.md, KEGG section: one process, through the slim fetcher, no live KEGG request); a record that would need a live KEGG call is counted as "cannot" and listed. Other databases: cache first, polite, through the fetcher.
For each run and set: solid steps; backed (passes a, b and c); **backed by a paper** = backed and the step has evidence of kind "paper"; backed share; covered.
Marks (from the brief, unchanged):
- M1 backed by a paper: mean(n1, n2) minus mean(o1, o2), on the standard rows, above max(5, |o1 minus o2|).
- M2 backed share: mean new not more than 3 points under mean old.
- M3 right steps lost: a step (same main compounds, same direction, or same KEGG/Rhea id) backed in both old runs and backed in neither new run, listed by row; and the reverse (gained in both new runs, in neither old), listed too.
Same three on the obscure rows, reported apart. Per-row table for both sets. A failed run counts as 0 for its row; also give the totals with row 401 left out on both sides.
Also from `C:/t/r4/kscore.py gemma@o1 gemma@o2 gemma@n1 gemma@n2` (already run by the main session, give it again as is): found, by paper, extra.

## Rules
`TMO=570 bash C:/t/slimfetch/run1.sh j413 C:/t/frz-b058 <label> <script or backed.py args>`, split by run so each call ends under 570 s; resumable. No `&`, no `python -`, no heredoc into python, never read `.env`, no glob over C:/t/fast or C:/t/slimfetch beyond j412, j413 and C:/t/r4/out/gemma@[on][12]. Weekly usage: stop at 88%.
RESULT.md in C:/t/slimfetch/j413/: marks with pass or no, both per-row tables, M3 lists, "cannot" counts per run, commands. Labels are the script's. Reply in six lines at most.
