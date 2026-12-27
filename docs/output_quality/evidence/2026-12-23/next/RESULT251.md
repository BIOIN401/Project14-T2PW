# Job 251 result: one enzyme box per step on the full map

Commit d7297b8a on slim/fetch-j251. Not pushed, not merged. No model call, no live run.
**Mark M4 is a No (3 of 10, needs under 4 to be a No). M5 is not judged here.**

## Cause
`out/drawing.py` `to_drawing_model` gave each step one drawing entity per recorded enzyme, and `vendor/diagram/render.py`
draws one box per entity per step. Seen on the ten drawn rows: 228 enzyme boxes for 147 steps with an enzyme.

## Built
- `slim/t2pw_slim/out/onebox.py` (new, 77 lines): on the drawing model only. Groups steps as the renderer merges identical ones,
  replaces their enzymes with one entity "first +N more" (names before bare numbers, the overview's rule, copied in three lines
  because overview.py belongs to job 247), lists every member with ids and flags in the hover text, wears the no-id mark only
  when all members lack an id, and moves regulation links to the box, naming the enzyme.
- `out/drawing.py`: +3 -2. `tests/unit/test_j251.py`: +49.
- The brief said about 25 lines. It is about 80, mostly the link moving and the hover text.
- Dashed and "added" marks: slim gives enzyme boxes neither today, so nothing was needed.

## Marks, ten rows of pool B, seed 251 (`list.txt`)
| Mark | Count | Verdict |
|---|---|---|
| M1 boxes = steps with an enzyme | 10 of 10 rows equal (228 boxes to 147) | pass |
| M2 names lost from hover, links lost or moved | 0 and 0 (10 links) | pass |
| M3 SBML and pathway.json changed | 0 of 10 SBML differ old/new, 0 run files or objects changed | pass |
| M4 area falls 15% or more / grows over 5% | 3 of 10 / 3 of 10 | **No** |
| M5 blind reader | pictures in `read/`, key in `key.json` | not mine |

Area ratios new/old by row 01 to 10: 1.24 0.81 0.90 0.59 0.80 1.02 0.91 1.18 1.08 0.89. Why some maps grow was not traced.

The one "lost" name `cmp.py` prints (row 01, "unknown") is a single enzyme that the renderer retitles "Unknown protein" in old
and new alike (`find.py` output). It is not a loss.

## Extra checks
- Regulation links at a shared enzyme, four more rows (`list2.txt`): 21 links, 0 lost or moved to another step, 9 now end on a box.
  M1 equal in all four.
- No complex with members was found in the saved rows searched. The complex case is a unit test on literal input only.
- 86 saved rows (j247 list plus listed g_ rows): 71 have a multi-enzyme step and their drawing model changes;
  15 have none and their drawing model is identical to the old one.
- `tests/unit`: 710 passed on the committed code (`unit/unit2.json`), 0 survivors.
- Solid steps gained or lost: 0 (drawing only).

## One rule to know
A regulation link between two enzymes of the same box keeps the two enzymes' own drawings, so the line stays visible.
That would add boxes on such a map. None of the 14 drawn rows had one.

## Scripts (all in this folder)
pick.py (list), draw.py (old/ and new/), cmp.py (M1 to M4), png.py (read/ and key.json), find.py and find2.py, count.py.
Old code is the export of e32f006b in base/.
