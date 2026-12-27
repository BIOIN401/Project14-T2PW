# Job 263 result (AI-made)

Branch `slim/fetch-j263`, commit `8c7e1a63`, from `slim/loop` cdce3812 ("old"). Not pushed, not merged. M4 not read.

## Fault
`count.py` (output `count.txt`) on 180 saved open rows: 23 draw a part (inner membrane, stroma, ER or Golgi membrane) as its own band beside
its organelle. They hold 83 reaction steps and 2 transports in the part. Cause: `out/drawing.py` `to_drawing_model` gave every place its own
state (`state_of[pl.key] = f"bs_{pl.key}"`); only `out/sbml.py` used `PART_OF`.

## Change (`out/drawing.py`, 400 lines)
- A part takes its organelle's state when both are drawn. Same `PART_OF` table, imported.
- `_own` writes the part's words into the finished SVG: in place of "place: from the pathway" ("inner membrane (pathway)"), else in a badge
  added under the step. A move inside one band says "to inner membrane", not "same place on both sides".
- Why on the SVG: `render.py` (off limits) has no field that prints a caller's words at a step.
- Lines: `t2pw_slim/` +33 -10 (the brief said about 15), `tests/` +48.

## Marks (`check.py`, output `check.txt`; reads the SVG and pathway.json, its own part table)
| Mark | Result |
|---|---|
| M1 | pool E: fewer in 16 of 16, more in 0. All 23 rows with a part: 22 fewer by every place name, 23 without crossing-line labels, 0 more |
| M2 | 85 moved steps (83 reactions, 2 transports), 0 without their part in print |
| M3 | step and transport keys lost 0, compounds lost 0. See g_5 below |
| M4 | not read by me |
| M5 | names over 10% covered, over half covered, badges over half covered: 0 old, 0 new, both views, 24 rows |
| M6 | pathway.json and SBML equal in all 50 rows drawn; 156 rows with no part: same drawing model; 26 of them drawn, SVG byte equal; unit 728 passed, 0 survivors |

## To judge
- **g_5 (pool E, not among the 10 read):** 48 step boxes become 45. Three pairs of identical steps, one copy in the part and one in the
  organelle, are now drawn once ("x2 in data") by the renderer's own rule. Their enzymes share one box: AT1G80600, AT1G75330 and
  AT2G37500 were printed before and are now only in the hover text. This is the 10 "protein lost" lines of `check.txt` (5 ids, 2 views).
  A strict reading of M3 may count it.
- j233_fresh24_207 (not pool E): place names 8 to 8. The part band goes, but the style turns from cell to bands, which prints a crossing label.
- Styles change in 4 rows (g_10, g_17 bands to spine; j221_w02, j233_fresh24_207 cell to bands).
- Canvas area new/old 0.56 to 1.39 (highest row 07, then 06 at 1.15).
- 6 of 157 part badges (both views, rows 06, 23, g_47) touch a molecule box, at most 10 px one way. "inner membrane (pathway)" is 14 px wider
  than the badge it replaces. In the old drawings 31 of 598 "from the pathway" badges overlap something (`over.py`, `over_old.py`).
- A badge added under a step with a stated place looks like a "place" badge, whose legend line says the paper does not say where.
- Row 30 keeps free-text places such as "Matrix face of the inner membrane": not in `PART_OF`, left as they are.
- No saved row has a transport between a part and its organelle. That case is covered by a unit test only.

## Reading set
`read/01..10/` (X, Y, `read/parts.txt`), key `key.json`. Seed 263, list `list.txt` written by `pick.py` before any drawing; new is X in 5, Y in 5.
I opened parts of picture 03 to check the badges; I give no judgement.

## Scripts
`count.py`, `pick.py`, `rows.py`, `draw.py`, `check.py`, `look.py`, `over.py`, `over_old.py`, `hit.py`, `read.py`. `old/` is a `git archive` of cdce3812.
Solid steps gained or lost: 0 (drawing only). No ERRORS.md row: the brief gives no number.
