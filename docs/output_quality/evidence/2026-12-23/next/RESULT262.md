# Job 262: two small repairs from the review of 257 (AI-made)

Branch slim/fetch-j262 from slim/loop cdce3812, worktree wt257. Not pushed. No model call, no live run. `out/drawing.py` not touched.

## Cause
1. `render.py legend_plan`: the "also at" entry says what the line means and nothing about a missing one (review finding 1).
2. `vendor/diagram/__init__.py _draw`: the second drawing was not guarded. Shown before the edit on the review's ring case: `ValueError: no room next to R7` (`ring.py`).

## Change
1. `also_at` notes `m.dashed_only`: a main molecule with 2 or more drawings, confirmed steps at one of them or none. Then the legend entry reads
   "also at R#, T# = drawn again at these steps; no line if only at dashed steps". It replaces the old entry and is narrower, so no row and no canvas height is added.
2. The two second renders and `whole()` are in one `try`; on any exception the first drawing stands.

## Dead end
The sentence as its own last entry added a legend row in 13 of 95 rows and took row 29 to 1.11 of the drawing before 257 (M4 no). Drawings are in `draw_row/`.
The reviewer's one-render form was not used: he found it changes g_3 (labels that touch only a text move too). I did not rerun it.

## Marks (the review's 95 rows)
| Mark | Result |
|---|---|
| M1 | 95 of 95 the same as the review's drawings of the merged code, but for the legend entry (`check.py`) |
| M2 | 0 rows wrong. 70 rows have such a molecule; the sentence stands in 60, the ones that also hold an "also at" line. Expected from pathway.json |
| M3 | the ring case draws, without captions (`ring.py`; also a unit test) |
| M4 | pathway.json and SBML 0 changed; 726 unit tests pass, 0 survivors; largest canvas 1.0998 (s_heme, second view) |

Lines: t2pw_slim +17 -9, tests in `tests/unit/test_j262.py`. Scripts: edit.py, t.py, e2.py, draw.py, check.py, ring.py, dif.py, w.py, unit.sh.

## Repair round 1 (review j262rev, AI-made)
1. The fallback now writes the error on the svg tag (`data-kept`), and `draw()` in `out/drawing.py` makes it a problem line, which `run.py` logs. The reviewer's form.
2. Legend: "also at R#, T# = drawn again at these confirmed steps; some repeats lack it". The earlier wording gave a wrong reason in some rows (finding 2).
Marks again: M1 95 of 95, M2 0 wrong (sentence in 60), M3 yes, M4 0 bytes changed, 726 tests, 0 survivors, largest canvas 1.0998.
Added check: a fault put into the second drawing on 3 rows (`trial.py`) gives a map and a line in 3 of 3; with no fault 0 lines in 95 rows.
Lines of the job against cdce3812: t2pw_slim +22 -9, tests +52.
