# Job 256 result: review repairs of job 254, and every enzyme in description.md

Branch slim/fetch-j251, two commits on b43e774d. Not pushed, not merged. No model call, no live run.

- 52610550 commit 1: review condition F1, the size deletions, the selfcheck.
- 4679db25 commit 2: enzyme list in description.md.

## Commit 1
- Enzymes that a regulation link names (target, source, or a step's own regulator) stand first in their box. Each is
  printed, joined by " / ", then "+N more".
- Legend: "a regulation line to such a box may act on one of its enzymes only", only when such a line is drawn.
- Removed the complex-first branch, the helper `to` (and its StopIteration) and the second unit test. The reviewer's reason
  holds: no saved row searched has a complex with members. A complex that is alone on a step is drawn as before.
- Selfcheck: 5 lines. It fails when a name in a box's list is neither printed nor in its hover text (the unit test removes a
  name from the SVG and sees the failure). The list is the one `one_box` writes, so it does not reread pathway.json.

## Commit 2
- `describe.py` +19: section "Steps with several enzymes", one line per drawn step, identical steps on one line as on the map.
- It stands before "## Details", because an existing test expects Details last. All old lines are unchanged.

## Marks (155 saved rows: j228/sc/new and plant/p3, 152 with a drawing)
| Mark | Count | Verdict |
|---|---|---|
| M1 regulated enzymes printed on the map | 27 of 27 link ends at a box; 0 of 287 links lost | pass |
| M2 enzyme names of drawn steps on the map or in description.md | 0 missing of 3978 step and enzyme pairs | pass |
| M3 pathway.sbml, pathway.json | 0 differ, 0 changed | pass |
| M4 every old description.md line still there | 155 of 155 | pass |
| M5 rows with no step of several enzymes: svg and description byte equal | 47 of 47 | pass |
| M6 unit tests | 710 passed, 0 survivors (`unit/u3.json`) | pass |

M2 is a text match: the whole description, or the printed node text with spaces removed. A short name could match by chance.
Selfcheck failures over the rows: 211 at b43e774d, 205 now, no row has more; 0 are about hover text.

## Lines since b43e774d
`t2pw_slim/`: +43 -18. `tests/`: +16 -13.

## How it was run
`run.py` draws and describes each row with one tree; `cmp.py` counts. `before/` is the export of b43e774d.
Early chunks timed out at the 570 s wrapper limit (the first version of run.py rendered each row three times). It was made
resumable, and the 18 rows written by the first version were redone. Every chunk ended with 0 survivors.
Scripts: edit1.py, edit2.py, edit3.py, run.py, ed.py, cmp.py, sc.py.
