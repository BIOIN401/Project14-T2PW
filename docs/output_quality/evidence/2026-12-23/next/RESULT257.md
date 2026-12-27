# Job 257: "also at R5" under a molecule drawn in two places (AI-made)

Branch slim/fetch-j257 from 0b04d025. Two commits, not pushed: dfb4446f (render.py, vendor note, test), 66529968 (vendor/diagram/__init__.py).
No model call, no live run. KEGG not needed.

## Outside the brief's files
`vendor/diagram/__init__.py`, 7 lines added, 1 removed. It adds the captions to the chosen drawing only, as job 259 did. Own commit so it can be judged.
Tried without it (captions on every candidate, render.py alone): 3 of 44 rows changed style (22, g_58, g_84), two canvases grew to 1.54 (22, g_84), steps changed order in g_58 and g_84.
So render.py alone fails M6 and "no step moved". Without 66529968 the captions are never switched on.

## Fault
One molecule in two places is two boxes with no line between them (the brief's question; job 250 rank 4). Counted by code: every one of the 44 pool D rows gets at least 4 captions, 480 in all (first view).

## What it does
`render.also_at`: a compound or nucleic acid with 2 or more step drawings touched by confirmed steps. Under each drawing: the confirmed steps at the other drawings that do not touch this one, 3 and "+N more".
No caption: side labels, carriers and currency (any family), proteins, a drawing only a regulation link names. The box grows 8 px and as wide as the line. One legend line.
Readings of the brief: "same words" means the same form "also at"; the lists differ by copy because each names the other copies.

## Marks (44 rows of pool D, old = 0b04d025)
| Mark | Result |
|---|---|
| M1 | 0 false, 0 missing over 480 captions (`check.py`, expected from pathway.json; it shares the drawing model, the family rule and the merge rule's meaning with the code) |
| M2, M3 | for the blind readers, not judged |
| M4 | names over 10% covered, the count of the job 259 reviewer: not more in any row, both views. His stricter "names hit" list reads 1 old, 11 new; it measures the 9.5 px caption at 12 px. At 9.5 px: 1 old, 1 new (`m4.py`) |
| M5 | pathway.json and SBML: 0 rows with changed bytes of 44 |
| M6 | largest 1.096; the 10 read rows 1.000 to 1.086 |

Also: style, tiers, order the same in 44 of 44; no pair of steps swapped sides by more than 25 px (first and second view).
12 plant rows with no caption: svg byte equal to old (`none.py`, `same.py`). Drawing time over 44 rows 216 s to 261 s, one run each.
`tests/unit`: 724 passed, 0 surviving processes. Lines: t2pw_slim +42 -3, tests +45.

## Dead ends
CAP_H 12 (box grows 12 px): canvas up to 1.134. Set to 8. First cut gave a caption to a regulator drawing (g_2, g_96): removed.
First `list.py` run did not exclude g_ rows (backslash paths); fixed and rewritten before anything was drawn.

## The read folder
`read/NN/X*.png`, `Y*.png`, `read/questions.txt` (20), `read/parts.txt`. Key: `key.json` (outside). New is X in 01 03 06 07 08, Y in 02 04 05 09 10.
Rows (`list.txt`, seed 257; `candidates.txt`): g_70 g_96 22 g_40 g_78 g_65 11 24 g_63 g_60. 14 candidates, all with 2 or more captioned molecules; no fill from chain-reader rows needed.
Answers list the step numbers as drawn; `runs_both_ways` and `transports` are there for the marker. The new legend line shows which picture is new.
I opened two tiles, `read/05/Y_1.png` and `read/02/Y_5.png`: captions inside their boxes.

No ERRORS.md row: the brief gives no number.

## Scripts
list.py, draw.py, check.py (output check.txt), m4.py, none.py, same.py, read.py, unit.sh. edit.py, ed2.py, dbg.py were one-off edits and looks.
