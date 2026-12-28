# Job 277 result: M1 to M7 and M9 pass. M8 waits for the reader.

Branch slim/fetch-j277 from slim/loop (cf14824e), commit 33ec25f2, not pushed. No model call, no KEGG call.

## Change (`out/overview.py`, 393 lines)
- `PER_ROW = 3`. `WIDTH` is computed from it: 1481. Singles stay two to a row, and fit.
- `FIT = max-width:100%;height:auto` on the svg root and on the page's img tag. The root style alone cannot shrink an img.
- `chains()` is not touched. Lines: t2pw_slim +6 -4, tests +14 -1.

## Marks (174 rows with a chain picture; `check.py`, `check.txt`)
Measured by headless Edge in a 1366 x 768 window (page 1342 x 676, 1327 px without the scrollbar), and at 1920.
| Mark | Result |
|---|---|
| M1 picture, box or word past the edge | 0 |
| M2 steps, molecules, enzyme words, side words, marks, prose lost, doubled or reordered | 0 rows |
| M3 overlapping boxes or words | 0 pairs before, 0 after (`sane.py` shows the detector finds one) |
| M4 smallest print | 12.24 px at 1366; at 1920 the same as before in every row |
| M5 height against before | median 0.898, max 1.356, none over 1.45 |
| M6 first main route row on the first screen, 106 rows with a main route | 768 px: 102 before, 102 after. 676 px: 97 before, 98 after. No row lost |
| M7 pathway.svg, .json, SBML, description.md | same hashes in three real write_outputs runs (02, sc_p_10, sc_s_carnitine), both trees |
| M9 unit tests | 732 passed, 0 survivors |

M2 joins a wrapped row back together (it drops the box repeated under "carried on from above") and compares prose without spaces:
in two rows a name now breaks at a hyphen (j224_b_dev24_120, p3_g_3).
More wraps: 354 against 230, so 3932 boxes drawn against 3808.
overview.svg alone (sc_p_10, 02) fits a narrow window, keeps its proportion, and stands at 1481 px in a wide one.

## M8 rows and read folder
`rows.txt`, written before any drawing (`rowpick.py`, seed 277): of 19 reading rows of 272 and 273 with a main route of 4 or more steps:
sc_p_10, 16, 17, sc_p_5, 13, 25, sc_s_catecholamine, sc_s_phaseic, sc_s_gibberellin, sc_p_30. No unread row with such a route is left;
the reader must be a fresh one who has seen none of them.
`C:/t/slimfetch/j277read` (QUESTIONS.md, r01 to r10 with X and Y, empty scratch). Key `key.json`, new is X in 5 of 10.
In the screenshots the page is exactly 1366 x 768. Labels and judgements are AI-made.

## Scripts
`rowpick.py`, `edit.py`, `build.py old|new` (j264 pages with each tree's chain picture and description; the map is not redrawn),
`m5.py`, `measure.py`, `check.py` (`fix.py`, `m2.py`), `sane.py`, `real.py`, `shots.py alone|read`. Old tree `old/` is slim/loop.
