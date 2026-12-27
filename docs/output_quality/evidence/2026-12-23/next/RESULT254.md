# Job 254 result: one enzyme box per step, the 13 rows of pool B

Same branch slim/fetch-j251, new commit on d7297b8a. Not pushed, not merged. No model call, no live run.
slim/loop had no change under `slim/t2pw_slim` since e32f006b, so `j251/base` (its export) is slim/loop's code.

## Repairs
- Legend line when a map has a grouped box: "+N more = N more enzymes of the same step; the hover text names them all"
  (`vendor/diagram/render.py` +2, noted in `vendor/__init__.py`).
- When some but not all enzymes of a box lack a database id, the box name ends "(1 of 3 without id)" and the hover says it.
  It is on the box. The "!" mark still means all lack one. 38 boxes in 12 of 13 rows carry the words.
- `onebox.py` +5 -3, test +3 -1. `tests/unit`: 710 passed, 0 survivors (`unit/unit.json`).

## Marks (M2 and M3 are the reader's)
| Mark | Count | Verdict |
|---|---|---|
| M1 boxes = steps with an enzyme | 13 of 13 rows (422 boxes before, 250 after) | pass |
| M1 names lost, links lost or moved, SBML changed, pathway.json changed | 0, 0 of 60, 0 of 13, 0 | pass |
| M4 rows over 1.5 times the old area | 0 (largest 1.18) | pass |

Area ratios new/old, rows 01 to 13: 0.80 0.91 0.94 1.17 0.73 0.76 0.93 0.73 0.94 1.18 0.84 1.04 0.49.

## Read folder
`read/NN/X.png`, `Y.png`, `read/questions.txt` (26 questions, no answers). Key and answers: `key.json`.
X is the new map in rows 01 03 05 07 11 12 and the old map in 02 04 06 08 09 10 13 (seed 254).
Questions are written by `q.py` from pathway.json: two solid steps x to m to y. Side molecules are left out by the renderer's own rule.
- Rows 01 07 12 13 are marked "relaxed": no two clean chains were there. A question there may use a reversible step, share a step
  with the other question, or start from a molecule with several solid users. 3 questions accept any of several chains
  (`any_of` in the key; the reader may give any listed pair: `passed_on[i]` goes with `then[i]`).
- No question was checked by eye against the pictures. The answers are from the file, not labels made by a person.

## Said plainly
- Rows 03 (line19), 06 (g_2), 09 (g_12) and 12 (g_58) were drawn once in job 251's link check, by the first version of the code.
  Their area ratios were printed then. No picture was made and no reader saw them. So "nobody has drawn them" is not quite true.
- The first run of `q.py` gave 24 questions; a second tier filled the short rows. X and Y did not change (`key_first.json`).

Scripts: `edit.py`, `e.py`, `draw.py`, `cmp.py`, `q.py`, `list.txt`.
