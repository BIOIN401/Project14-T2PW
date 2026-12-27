# Job 264 result (AI-made): NO by M6

Branch `slim/fetch-j264`, commit `62048f26`, from `slim/loop` 58d5d5a3 ("old"). Not pushed, not for merge. No read folder: a mark is a no.

## Change
- `out/drawing.py`: a part takes its organelle's band when both are drawn (`PART_OF`); moved steps and transports carry `own_place`.
- `out/onebox.py`: `own_place` joins the identical-step key. The brief's file list does not name this file; its "both identical step keys" does.
- `vendor/diagram/render.py`: `own_place` joins the step key and the transport key, and is printed under the step. An inferred part replaces
  "place: from the pathway" with "... (pathway)"; a stated part gets a plain badge. The loop caption prints the part. No SVG edit.
- Lines: `t2pw_slim/` +23 -10, `tests/` +52.

## Marks (`check.py` run on the old tree, output `check.txt`; reads the finished SVGs and pathway.json, own part table)
| Mark | Result | Verdict |
|---|---|---|
| M1 | 29 rows hold a pair, 28 draw both: fewer bands in 28 of 28, more in 0 | pass |
| M2 | 126 moved steps, 0 without their part; 0 places printed that a record does not have; 0 stated parts under the "not said" badge | pass |
| M3 | step and transport keys, step numbers, enzyme names, molecule names gone from print: 0 | pass |
| M4 | not run | - |
| M5 | rows with more names covered 0, with more badges covered 0 | pass |
| M6 | line crossings over the 28 rows 2125 to 2469 (+16.2%); with g_3, which draws no pair, 2238 to 2582 (+15.4%) | **no** (over 14%) |
| M7 | pathway.json and SBML equal in 217 of 217 rows; 188 rows with no pair: SVG and HTML equal (4 draw nothing in both); unit 730 passed, 0 survivors | pass |

Crossings rise in 19 rows, fall in 4 (06, g_2, g_81, p_6), same in 5. Largest: s_carotenoid 237 to 330, 07 96 to 147, g_5 102 to 148, p02 193 to 239.

## Why crossings rise
One look, after the marks. The merge itself puts both routes in one band; 263 had the same merge and +14%. Most of the extra in 264 is g_5:
its three twin pairs stay two boxes now (6 new "same as" badges), and the row goes from fewer crossings (263) to 102 to 148.
No repair was tried: the mark had landed, and I did not find the layout cause at line level.

## Also
- Style changes in 5 rows (g_10, g_17, s_carotenoid bands to spine; w02, fresh24_207 cell to bands).
- Canvas area new/old 0.61 (g_5) to 1.39 (07).
- The list for the reading (`list.txt`, seed 264, 10 rows) was written before any drawing. `candidates.txt` shows the draw.
  Drawings of both sides are in `out/old` and `out/new`, so a read folder needs no new drawing.
- Solid steps gained or lost: 0 (drawing only).

## Scripts
`rows.py`, `pick.py`, `draw.py`, `draw.sh` (log `draw.log`), `check.py`. `old/` is a `git archive` of 58d5d5a3.
`check.py` uses the overlap scan of the 253 and 259 reviews and the crossing count `vendor/layout_metrics.py`, both from the old tree.
