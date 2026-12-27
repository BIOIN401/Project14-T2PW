# Job 259, code review (AI-made)

**Label repair alone (`fab2aed8`): APPROVE. It can merge now, without part 2.**
**Repair and part 2 (`c85de2ec`): REQUEST CHANGES.** A closed loop of dashed steps can lose its whole drawing (finding 1), and one row stands over the canvas pass mark (finding 2).

Own scripts in `C:/t/slimfetch/j259rev/s/`, results `ms.json`, `md_*.json`, `kg_*.json`, `times.tsv`. Trees are `git archive` copies. No live KEGG request, no model call.
Drawings: 138 rows in three trees. 98 are the coder's own (7 rows redrawn by me in each tree, all 21 byte equal), 40 are rows he does not name, drawn by me.
Made before I read RESULT.md: every count but the unit tests, the merge check and most of the width runs of question 5. TASK.md had already told me the coder's counts of question 2.

## Counts
| | loop 11dc69dc | repair | repair and part 2 |
|---|---|---|---|
| **M1**, 75 rows of 253: box pairs / names over half covered | 9 / 6 | 0 / 0 | 0 / 0 |
| g_42, p_3, p_6 | 10 / 6 | 0 / 0 | 0 / 0 |
| 40 rows the coder does not name | 0 / 0 | 0 / 0 | 0 / 0 |
| all 138 rows | 25 / 14 | 0 / 0 | 0 / 0 |
| names over 10% covered, 138 rows | 23 | 0 | 0 |
| the other view of the toggle, pairs / over half | 26 / 15 | 0 / 0 | 0 / 0 |
| **M2**, 157 rows: confirmed joins lost, told route small, SBML, molecules missing | - | 0 each | 0 each |
| `orient()` output but for the new field | - | not touched | differs in 8 rows, exactly the 8 with a cache miss: the new note |
| **M3**, all KEGG failing, 157 rows | 17 at most | not touched | 18 at most, never more than 1 more |
| **M6**, largest canvas | 1 | 1.00 | **1.20** (s_gibberellin). Next: p_18 and g_63 1.14 |
| style, tiers or band order changed | - | 0 | 0 |
| drawings equal to the loop | - | 130 of 138 | 34 of 138 |

The 40 new rows held no covered name in the loop, so for the repair alone they show only that nothing else moves. For part 2 they are a real test, and it holds.
The coder's M1, M2 and M3 numbers are right.

## Findings, part 2
### 1. High, blocks. A ring opened by an off-map mark costs the whole drawing
`vendor/diagram/__init__.py:122-124`. The style is chosen on the model without the marks. If that is the ring, the ring is drawn again with the marks. When a mark makes a molecule of the loop
small, the loop is open and `render.layout_ring` raises "no ring: no closed loop of four steps or more". Nothing in `_draw` catches it.
Shown end to end with `draw()` on a small made-up pathway (`s/ring2.py`): 6 or 8 dashed steps in a closed loop, one link left out by the map.

| Tree | without `map_drawn` | with it |
|---|---|---|
| repair | ring, svg written | ring, svg written |
| part 2 | ring, svg written | **"drawing failed: ValueError", no pathway.svg and no pathway.html** |

The same loop of confirmed steps is safe, the join guard keeps the link big. No ring was chosen in any of the 138 saved rows, so it is rare. When it happens the user has no map at all.
Fix, 3 lines: catch the `ValueError`, keep the drawing already chosen and go on with the model without marks. Tried in a scratch copy: all cases draw.

### 2. Medium. Canvas of s_gibberellin 1.20 times the loop
The brief: at most 1.15 in every row is a pass, over 1.30 is a no. 1.20 is between, so "not decided, not merged" by its own words. The coder did not have this row.

### 3. Medium. More labels stand at another step
Gap between a side label and its own step, against the nearest other step, default view, 138 rows.

| | loop | repair | part 2 |
|---|---|---|---|
| side labels | 4212 | 4212 | 4985 |
| gap to own step: median, 95 of 100 below | 29, 118 | 29, 122 | 29, 136 |
| over 150 px from its step | 108 | 114 | 176 |
| nearer to another step by more than 20 px | 76 | 81 | **222** |

- The other side of it: the 773 molecules that part 2 makes small were far away as big boxes. Their median gap falls from 191 to 29 px. 602 come nearer by 50 px or more, 12 go further.
- The labels that were small before pay for it: 319 go 50 px or more further out, 45 nearer.
- Worst: line 16 R7 L-glutamate 1262 px from its step (142 from R44), 2-oxoglutarate 846. g_81 R6 NADH 29 to 579, H+ 92 to 679. Line 05 R4: 8 labels stand under R6 and read as R6's.
Each still has its line. The blind reading (M5, others) has to say if it hurts. Line 05, 16 and g_81 are not among its rows.

### 4. Low
- `render.py:1128` `SLOT_W = 300`, see question 5.
- Joins of two dashed steps still go: 19 on 157 rows, some real (O-succinylhomoserine g_94, sulfite s_taurine). Also succinyl-CoA in line 23 R25, and iodine. No mark covers them but M4.
- A `get/cpd` lookup that fails leaves the lists without the twin check, so a molecule under a second id can go small on that run. The note says so in general words.

## Findings, repair
None blocks.
- Low, `stubs.py:36-60`: the nearest free spot does not look at whose step it is near. 58 labels moved on 8 rows, median 70 px, most 210. Six now stand nearer to another step by more than 20 px and did not
  before: line 16 R22 oxygen, R23 S-adenosylhomocysteine (26 to 184 px), R28 water, R47 water; g_42 R24 NADP+; g_81 R24 phosphate. In the picture of line 16 the oxygen of R22 sits just above R10.
  Its line leads to R22. Against that, 14 names that could not be read now can. Better later: take a spot nearest to its own step first, any other only if there is none.
- Low, `stubs.py:28` `crowded` looks at boxes only. A label that covers only a text does not start the repair. Seen once, partly: line 17 R38, CO2 over the end of "place: from the pathway" (part 2 drawing).

## The seven questions
1. **Readable?** Yes, 0 covered in 138 rows, both views. At its own step: the repair moves 6 labels of 4212 beside another step, part 2 many more (finding 3).
2. **Lines and enzymes.** My count, 138 rows, default view: lines through a box 112, 110, 108; without p_17 (34 to 4) it is 78, 76, 104, so the coder's direction holds. More in part 2: p_14 8 to 19, line 15 1 to 7,
   line 17 0 to 6, line 06 1 to 4, g_47 2 to 5. I looked at 15 and 17: they are the short legs of a label clipping the corner of the step's own next big box. The box hides the line and no name is touched. Mild.
   Enzyme beside another step: 4, 7, 9. Repair: line 16 0 to 2, p_6 1 to 2. Part 2: line 16 4, line 11 1. The enzyme did not move, a label between left, and its line still leads to its step. Blocks neither target.
3. **Time, five biggest rows, seconds, one run each** (steps in the file): p_5 (139) 89, 89, 138. p_17 (109) 37, 37, 64. s_carotenoid (80) 25, 25, 53. Line 16 (72) 28, 27, 31. p_12 (70) 12, 12, 20.
   The repair costs nothing to see. Part 2 costs up to about twice, because the chosen drawing is made two more times. Not a block.
4. **My four findings on 253.**
   - Covered names: met.
   - Failing KEGG: met. It stops at the first failure, one note, after the turns. New extra requests on a cold cache: median 1 map file, 2 records, 1 compound request, at most 45 in all.
   - `drawing.py` over 400 lines: met, 382.
   - Id twins: met. g_24 R13 fructose and g_70 R13 aspartate stay big.
   - Also met: monoiodotyrosine (line 12 R20) and beta-alanine (line 26, g_36) stay big, the empty route no longer raises, and the stand-in fetcher is gone from the tests.
5. **The 300 px.** Set on one row, yes. No reason for the number in the code. I drew 14 rows at 200, 300, 400 and with no stacking. Only on line 05 (2.25 without, 1.05 with) and s_gibberellin (1.81 without, 1.20 with) does stacking
   save much canvas, p_13 a little. On the other 11 the width changes nothing in size. Covered names 0 at every width. Labels beside another step, all 14 rows: 56 at 200, 49 at 300, 38 at 400, 39 with none.
   So stacking has a general reason (a step with many labels makes the map very wide), the number has none. At 200, s_gibberellin is 1.05 and 05 0.91, but more labels stand at a wrong step.
   Better: stack only when the row would be wider than the step's column needs, and give the rows their height in the layout.
6. **Size.** Files: all under 400 lines but `render.py`, vendored, 4005, which `slim/RULES.md` allows. The repair is small for what it does; nothing must go. In part 2, `_plain` with its second drawing (about 13 lines) and `slot_rows`
   (about 20 lines) are there for the canvas mark. The first `m.whole()` at `__init__.py:124` is thrown away when labels are crowded.
7. **Merge.** `git diff 11dc69dc 099dbfb4` holds no part 2 code, so the take-out is clean. `slim/loop` stands at 11dc69dc, so both targets merge without a conflict. If the history should not show the take-out, a squash gives the same files.

## Lines and tests
| | `t2pw_slim/` | `tests/` |
|---|---|---|
| Repair | +76 -3 | +31 |
| Part 2 on top | +137 -13 | +42 |
`tests/unit` on the worktree (`c85de2ec`): 724 passed, 0 survivors. On an archive copy of `fab2aed8`: 719 passed, 1 failed (`test_lookups`), and the same one fails on an archive copy of the loop (717 passed), so the coder's 720 fits.
No fake replies, no `t2pw` import, no environment read, no name or id added for a row.

## What the report left out
The ring case. The distances (he says so). The times (he says so). That s_gibberellin passes 1.15 (not among his rows).

## Not checked
- M4 and M5, done by others. No reader has seen the repair alone. By its counts it changes 8 drawings of 138.
- Distances in the second view. Live KEGG. Eight rows (25, g_12, g_35, g_42, g_51, g_53, g_76, s_caffeine) lack a cached KEGG answer and show less of part 2 than a live run would. 26 of 157 rows have no drawn list.
- The ring case on a real run: none of the saved rows is drawn as a ring.

## For the product owner
Nothing.
