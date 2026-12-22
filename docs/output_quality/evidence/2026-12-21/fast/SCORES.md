# Fast iteration scores, 2026-12-21

All runs are cached reruns from frozen worktrees, 2 rows at a time, combined request rate kept at one default
process (PAR_TOTAL=4). Scripts and sets are in this folder (`par2.sh`, `row.sh`, `fastscore.py`, `pbscore.py`).
pb36 gold is built from the PathBank database after the runs finished, cached in scratch (`C:/t/fast/pbgold/`),
never in `slim/tests/gold`. Hold rows (19, 20, 22, 24, 25, 28, 29, 31, 33, 36) are reported as totals only.

Keys: `s_` scored set, `p_` pb36 tuning row, `g_` plant row (only solid and possible counts; no gold).

## Baseline, code eba30c46 (24 rows)
See `base24_eba30c46.txt`. Scored and pb36 rows:
s_carotenoid 36/42 (16 extras), s_folate 6/15 (21), s_histamine 11/17 (8), s_pterin 3/8 (9),
p_1 13/17 (15), p_3 6/11 (11), p_9 0/40 (0), p_15 16/43 (19).
Plant name fixes: rows 30, 33, 35, 38 now give output; row 34 (2-methylpropanal) still finds no paper.

Hold rows on eba30c46: 45/135 found, 93 extras, 4/10 passing.
(Hold rows on ce01af6b, the pb36 batch: 47/135, 95, 4/10.)

## Job 58, solid only on the own KEGG map (branch slim/fetch-j58, not merged)
Fast set against the baseline: p_9 0 to 28/40 (extras 0 to 12), s_histamine 11 to 14, p_1 13 to 11 (extras 15 to 11),
s_folate 6 to 1 (extras 21 to 12). Plant solid counts fall on rows 2, 3, 9 and rise on row 5 (the new row 5 steps are
wrong, per the review). Hold rows: 49/135, 79 extras, 5/10.
Review: `job58_review.md` (approve with conditions; condition A needs the PO).

## Job 59, off_route fallback and SBML no-change filter (merged f1bbe76e)
Fast set: no found or pass change. Extras fall on p_1 15 to 14, p_15 19 to 17, p_3 11 to 5 (9 steps demoted, all
extras). Plant row 60: one step demoted (right). Other rows unchanged.
pb36 row 4 (tuning, not in the fast set): 11/18 to 10/18, extras 12 to 11, still passing. The lost step is
F6P to G6P; cause is the glucose 6-phosphate identity split (ERRORS A42).
Hold rows: 45/135 found, 92 extras (93 before), 4/10.
Review: `job59_review.md` (approve with conditions; conditions 1 and 2 done).

## Model test, claude-sonnet-5.5 against gemma-4-31b (10 rows, eba30c46)
s_folate 6 to 11/15 (extras 21 to 37, now passing). s_histamine 11 to 10 (extras 8 to 5).
Plant judgement (`model_test_judgement.md`): of the solid steps found by only one model, gemma has 5 right,
51 outside the pathway, 12 wrong; sonnet has 9 right, 50 outside, 10 wrong, 5 not judged. Wrong steps from papers
do not fall (5 against 6). Kept papers differed in all 8 judged rows, so paper choice drives most of the change.
One run each.
