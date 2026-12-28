# Job 273 part B: the main route is marked on the full map (2026-12-27, AI-made)

Branch `slim/fetch-j273` from `slim/loop` a4cbf372, commit b2044add. Not pushed, not merged.
Code: new `out/mainroute.py` (118 lines; `drawing.py` had no room), `out/drawing.py` +5 (385 lines). `tests/unit/test_j273.py` +36.
`t2pw_slim/` +123 -0, `tests/` +36 -0.

## What it does
`draw()` calls `marked()` last, after the strip notice and the "apart" list. Route = the "Main route" part of `overview.svg`
(the same `route_steps` and `chains` calls). Classes, one `<style>`, one arrow marker of fixed size and one legend row are added.
Line bridges on a route line take the colour too. The strip caption is blanked when the strip is not exactly the route.
Colour #B000D0 (light), #F27CFF (dark), line width 4 (from 1.5). The legend text depends on `run.main_route.from`.

## Marks
New side: `apply.py` runs `marked()` on the saved SVGs of `j264/out/old`, written as `draw()` writes them.
A real `draw()` on sc_p_30, sc_p_9, 01, j223_p08, sc_s_caffeine, sc_p_27, sc_s_choline gave the same bytes (`real.py`, then `df.py`; `real.py`'s own svg line
was run before the line-ending fix and shows False there). SBML equal to the old side on those 7.

217 pool rows, 213 with a `pathway.svg`. 112 store a route; 106 of them show a "Main route" on `overview.svg` and are marked.
6 store one step only (28, j221_w01, j223_p09, j224_a_dev24_113, j224_a_pb36_27, sc_p_27): no `overview.svg`, no mark, same bytes.

| Mark | Result | Script |
|---|---|---|
| Steps marked, both views (150 views) | 858 of 858, each once; none undrawn | check.py |
| Links marked | 1716 of 1716 (step sides); 998 of 998 molecules per view have a marked box | check.py |
| Marks off the route | 0. 1170 marked boxes, 0 away from a marked line. 1011 bridge pieces marked, by coordinates | check.py, check3.py |
| Steps equal the overview's "Main route" | all 106 | check.py |
| No stored route | 101 rows with a `pathway.svg`, 0 changed; the 6 one-step rows 0 changed | check.py |
| Nothing moves | with the additions taken out, every marked SVG equals the old one byte for byte, captions apart | check.py |
| Strip captions | 37 views with one: 26 blanked, 11 kept | check.py, check3.py |
| Legend and panel | one row, 24 px; 51 panel views move as one group; canvas +24 | check.py |
| Selfcheck | 3819 messages old, 3819 new; no row with more or with a new one | sc.py |
| Unit tests | 729 passed, 0 survivors | |
| Route labels | 0 of 12 wrong (part A, ROUTES.md) | |
| Map-only reading (11 of 12), which is easier | NOT RUN | |

## Read folder
`C:/t/slimfetch/j273read`: r01 to r12, spares s1 and s2, empty `scratch`. Each: `X.svg`, `Y.svg`, light-scheme PNGs, tiles for large maps.
Key: `C:/t/slimfetch/j273/key.json` (row, which side is new, route steps and box names). New is X in 6 of 12 (random).
Scripts: `build.py`, `shot.py`, `keyroute.py`.

## Seen by eye
Looked at: sc_p_30, sc_s_catecholamine, 13, sc_p_9 (dark scheme, the machine's default), sc_p_35 (light).
The route is easy to follow on all five. On sc_p_9 (5517 px wide) it is long and winding, and only its first route (valine) is stored as route.

No solid step is gained or lost: drawing only. Known steps unchanged.
No `slim/ERRORS.md` row: the brief gives no number.

## Review fixes, commit 15d771f8 (findings 1 and 2)
- Legend words for a route no model chose: "main route, as in the text: a chain of confirmed steps picked by code". The same claim in describe.py is left (job 276).
- A route step with no pill, or with no line to one of its two molecules, raises; `draw()` keeps the plain map and reports it.
- All pool rows against b2044add: 207 SVGs equal, 6 differ in those words only (j221_w12, sc_p_10, sc_p_17, sc_p_30, sc_s_caffeine, sc_s_spermidine), 0 raise (`apply.py`, `only.py`, `check.py`).
- `git merge-tree` with slim/loop cf14824e: clean. `route_of` on the merged tree equals the branch on all 217 rows (106 with a route, 604 steps) (`routes.py`).
- Unit tests: 731 on the branch, 736 on the merged tree, 0 survivors.
- Lines for part B in all: `t2pw_slim/` +128 -0 (mainroute.py 123, drawing.py 5), `tests/` +44 -0. This commit: +15 -2.
- The marks table above says 729 tests and names the first commit; the other counts stand (check.py rerun).
