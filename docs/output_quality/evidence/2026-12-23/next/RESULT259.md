# Job 259 (coder, AI-made). Nothing labelled, no picture judged, no model call, KEGG from cache only

## Branch slim/fetch-j259 on 11dc69dc, not pushed
| Commit | What |
|---|---|
| `015fa6cc` | label repair, first form |
| `fd2293a7` | part 2 of 253, first form |
| `099dbfb4` | takes `fd2293a7` out again |
| `fab2aed8` | label repair: runs on the chosen drawing only |
| `c85de2ec` | part 2 again, on top |
- **Label repair alone: merge `fab2aed8`** (its net diff against 11dc69dc holds no part 2). **Both: merge `c85de2ec`.**
- `015fa6cc` alone is not to be used: it changed which style won. Line 07 went from two tiers to one, canvas 1.56 times the loop. History was not rewritten.
- Lines, repair: `t2pw_slim/` +76 -3, `tests/` +31. Part 2: `t2pw_slim/` +137 -13, `tests/` +42.

## Cause of the covered names
Labels are placed by row and slot; `render.unoverlap` tries one move per pair, only for some pairs, and gives up. Nothing checks at the end.

## Repair
New `vendor/diagram/stubs.py`: after the other nudges, each side label that meets another box or a region title moves to the nearest free spot inside its
own place box. None is dropped. `diagram/__init__.py _draw` does this only to the chosen drawing, and only when a label meets something.

## Part 2 on top
- `_off_map` is now `out/offmap.py`. `drawing.py` 382 lines.
- `map_drawn` runs after the turns, stops at the first KEGG failure, leaves one note.
- Twin ids by name: built (about 10 lines). g_24 R13 fructose and g_70 R13 aspartate now count as drawn, from the cache.
- A molecule a confirmed step shares with a dashed step stays big.
- Stand-in fetcher test replaced by literal text tests.
- Two things the brief did not ask for, needed for M6: off-map marks never choose the style; where off-map labels make one side of a step
  wider than 300 px they stack in rows (line 05 had 10 labels in one row, canvas 2.25 times).

## Marks (counts)
| Mark | Repair alone (`fab2aed8`) | Part 2 (`c85de2ec`) |
|---|---|---|
| M1 the review's 75 rows: box pairs / names over half covered (loop 9 / 6) | 0 / 0, no row worse | 0 / 0, no row worse |
| M1 all 98 rows drawn (loop 25 / 14) | 0 / 0 | 0 / 0 |
| M1 names over 10% covered, 75 rows (loop 9) | 0 | 0 |
| M2 confirmed joins lost, told route small, SBML, molecules missing | 0 each | 0 each |
| M2 steps, status, `pathway.json` after `orient()` (new field and note aside) | not touched | 0 rows differ of 96 |
| M3 asks with all KEGG failing, 96 rows | not touched | at most 1 more per run (282 to 376 in all) |
| M4, M5 | not for this commit | not judged here |
| M6 largest canvas against the loop, 98 rows | 1.00 | 1.14 |
| M7 `tests/unit` | 720 passed, 0 survivors | 724 passed, 0 survivors |
- H9 rows g_42, p_3 R16, p_6: box pairs 10 to 0, names over half 6 to 0, in both.
- Repair alone: 90 of 98 drawings are byte equal to the loop.
- Part 2: 412 links made small in 80 of 96 rows.

## Outside the marks (selfcheck, 98 rows, `sum.py`)
| | loop | repair | part 2 |
|---|---|---|---|
| overlaps | 11 | 0 | 0 |
| line runs through a box it does not end at | 80 | 76 | 105 |
| enzyme stands next to another step | 6 | 11 | 12 |
- **Part 2 adds 29 lines through boxes.** More side labels, so more lines cross them. I did not look for a repair.
- The enzyme count rises where a label that stood between an enzyme and a step was moved away. The enzyme did not move.
- A moved label can stand further from its step. On 12 rows of the first form most moves were under 100 px, the largest 210 px. A label moved off its row is
  drawn with a routed line to its step. Not measured again on the final form.
- Arrowheads are not checked on their own. A moved label keeps 4 px from other boxes and off the other short legs.
- A drawing with a covered label is drawn once more, so it takes a little longer. Not timed.

## Not tested (cache misses; the first miss ends that row's lookups)
Note left on rows 25, g_12, g_35, g_42, g_51, g_53, g_76. No drawn list at all: g_29, g_42, g_51, g_7. Missing: rn00975, rn00402, rn00791 kgml and three
`get/cpd` batches. So part 2 shows less on those rows than a live run would (g_42 is drawn as the repair alone draws it, plus nothing).

## For the reviewers
- Readers: `read/01..10`, X against Y, loop 11dc69dc against part 2. Key `key.json`. Rows `picked.txt` (seed 259, written first):
  03 g_77 g_47 14 g_38 g_53 g_43 g_6 g_69 g_11, from 62 rows where part 2 acts that no reader of 253 saw.
- M4: `sheet_m4.tsv`, 49 links on the 6 rows of pool C 253 did not label (15 23 g_21 g_43 g_94 g_98).
- `sheet_read.tsv` 26 links on the reader rows. `sheet_all.tsv` all rows.

## Scripts (j259/)
`rows.py`, `d.py` (draw), `count.py` and `all.py` (the review's cover count), `same.py`, `sm.py`, `sum.py`, `chk.py`, `m3.py`, `m3c.py`, `m6.py`, `m6c.py`,
`pick.py`, `png.py`, `sheets.py`, `e*.py` and `edit*.py` (edits). `measure.py`, `compare.py`, `fill.py` are those of j253.
Trees: `loop/` 11dc69dc, `t1/` fab2aed8. Drawings used: `draw/loop`, `draw/fix1`, `draw/p2` (other `draw/` folders are earlier forms).
