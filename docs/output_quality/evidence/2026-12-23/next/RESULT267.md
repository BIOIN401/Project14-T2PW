# Job 267 result (AI-made): NO by M5

Branch `slim/fetch-j267` from `slim/loop` 814b8215, commits `2c01fb44` (code and test) and `6c0aa320` (note). Not pushed, not for merge.
No read folder and no key: a mark is a no, so M7 was not run.

## Cause
`vendor/diagram/render.py` decorate() set a pill for every stated number, 1 included (`if e.coef:`), and put "1 " before a small label.

## Change
- render.py: no pill and no label prefix for 1; legend line says no number = one, or not stated.
- selfcheck.py: a 1 need not be shown; a drawing with data-coef needs that legend line.
- tests/unit/test_j267.py. Lines: `t2pw_slim/` +13 -5, `tests/` +35.

## Marks (check.py, sc.py, why.py, style.py; old side `j264/out/old`, `git diff 58d5d5a3 814b8215 -- slim/` is empty)
217 saved rows, 213 drawn, 4 draw nothing on both sides.
| Mark | Result | Verdict |
|---|---|---|
| M1 | 1x pills and "1 X" labels: 9485 to 0 (all views) | pass |
| M2 | other numbers in print 1079 to 1079, lost 0; numbers of pathway.json printed 1075 to 1075, lost 0 | pass |
| M3 | pathway.json and SBML bytes differ 0; step keys, step numbers, enzyme names, molecule names lost 0; hover texts lost or gained 0 | pass |
| M4 | names more than half covered 1 to 1; crossings 9299 to 9222 (-0.8%), 23 rows more, 42 fewer | pass |
| M5 | over 1.05: 5 rows; over 1.15: p3_g_32 1.25, p3_g_23 1.29, 22 1.50, sc_s_choline 1.98 | **no** |
| M6 | selfcheck messages 3819 to 3782 in total; 6 rows have more (18, 20, p3_g_25, p3_g_96, sc_p_10, j239-base_r18); removed 2x found in 54 of 55 | total pass, not by row |
| M7 | not run | - |
| M8 | 728 passed, 0 survivors | pass |

## Why M5 (no repair tried)
The drawing is chosen among styles by score. Without the pills the score changes and 15 of 213 rows take another style.
All 5 rows over 1.05 went from bands to cell. With the same style, the largest area ratio is 1.031.

## M6 detail
The new messages in the 6 rows are lines running through a box (5 rows) and one enzyme beside another step. By message kind, line-through
messages fall (484 to 478, 310 to 279). Row 16's removed 2x is not found: the same step and molecule has two such pills and selfcheck
looks for any one of them, as before this job.

## Reading list
`list.txt` (seed 267, 10 rows, `candidates.txt`, `pick.py`). Written while the new side was still being drawn, before any new drawing
was opened; it reads old drawings and past read lists only. Job 261's read folder was not counted as a reading.

## Also
Solid steps gained or lost: 0 (drawing only). Known steps: unchanged. No `slim/ERRORS.md` row: the brief names no number and not that file.
