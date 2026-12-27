# Job 257, code review (AI-made)

**APPROVE the code** (`66529968`, base `0b04d025`). Merge still waits for M2 and M3, which I did not look at. No finding blocks.
One line of the legend should change first or right after (finding 1).

Own scripts in `C:/t/slimfetch/j257rev/s/`, numbers in `chkD.json`, `chkO.json`, drawings in `draw/old` and `draw/new`. I drew 95 rows in both trees: the 44 of pool D and 51 the coder does not name
(`s/other.txt`). My 44 new drawings are byte equal to the coder's. No model call, no live KEGG request.
Made before I read RESULT.md: every number but the size variant and the ring sweep. TASK.md had already told me the coder's M4 counts.

## Marks
| Mark | Pool D, 44 rows | 51 other rows |
|---|---|---|
| **M1** captions, first / second view | 480 / 280 | 609 / 418 |
| M1 false | **0** | **0** |
| M1 missing by the brief's rule | **0** | **0** |
| **M4** names touched over 2 px, printed size, first view, old / new | 1 / 1 | 1 / 4 |
| the same, second view | 0 / 0 | 3 / 6 |
| captions touched, both views | 0 | 0 |
| the count of the job 259 reviewer (over 10% hidden) | 0 / 0 | 0 / 0 |
| **M5** `pathway.json`, SBML, also `overview.svg`: rows changed | 0 | 0 |
| **M6** largest canvas, first / second view | 1.096 (04) / 1.095 (03) | 1.094 (s_carotenoid) / 1.0998 (s_heme) |
| style, tiers or band order changed | 0 | 0 |
| pairs of steps that change sides | 0 | 0 |
| rows with no caption: svg changed | none such | 0 of 15 |

How M1 was checked (`chk.py`, imports nothing from `t2pw_slim`): every process line is followed to the box it ends at, so each copy gets its steps from the picture. A caption must name exactly the confirmed
steps at the other copies and not its own, the "+N more" must add up, and each named step must be drawn, hold the molecule in `pathway.json`, and be neither possible nor a summary. The line must fit its box.
One line in each view of the 51 rows could not be followed to a box.

## The reader's cases: all by design, none a miss
| Row | Molecule | Confirmed steps at the copies | Copies only dashed steps touch |
|---|---|---|---|
| g_40 | pyridoxal phosphate | plastid R3, R4, R5, R6 | cytosol R7; not stated R12 |
| g_60 | 2-phosphoglycolate | plastid R1 | not stated R12, R17 |
| g_60 | glycerate | not stated R3 | cytosol R8, T1; plastid T1 |
| g_60 | serine | peroxisome R15 | cytosol R7; not stated R20, R21 |
| g_60 | glycine | peroxisome R15 | cytosol R7 |
| g_70 | arginine | plastid R14 | not stated R3 |
| 22 | solanesyl diphosphate | plastid R1 | not stated R8 |
| 11 | 1-methylhistidine | none | not stated R1; cytosol R4, R5 |

Each has a confirmed step at one copy at most. The rule needs two. In the same drawing of g_60, glycolate has the line on all three copies (R5, R13), even on the copy only dashed steps touch.
M1 holds. **The legend does not say this.** It says what the line means, not what a missing line means. A reader would take the missing line for "not the same molecule". See finding 1.

## Findings
### 1. Medium, does not block. A missing line reads as "another molecule"
`render.py:3768`. Of 692 molecules drawn big in two or more places on 95 rows, 454 have the line in some copy and 238 have none:
| Why none | Pool D | Other |
|---|---|---|
| confirmed steps at one copy, dashed at the others | 63 | 85 |
| no confirmed step at any copy | 49 | 21 |
| currency or carrier drawn big | 7 | 13 |
At least one such molecule stands in 74 of the 95 rows.
Smallest repair, no box moves: the legend line becomes "also at R#, T# = the same molecule is drawn again, at these confirmed steps; one drawn again only at dashed steps has no such line".
Wider repair, one condition less in the code: drop `if sum(bool(at[n]) for n in ns) > 1` at `render.py:617`. A dashed copy then names the one confirmed copy (the confirmed one still has no line). That is true too, and it answers seven of the eight
cases above (not 1-methylhistidine). Captions rise from 1089 to 1256. It departs from the brief's words, and M4, M6 and the readers would have to be run again.

### 2. Low. The main molecules of two pathways count as currency
`render.py:611`, `not n.fam`. On p_5 (purine) GMP and AMP, on p_6 (pyrimidine) UMP, UTP and CMP are drawn big in two or three places with confirmed steps at each and get no line. The brief says "currency get none",
so this is by its words. `not n.side` alone already leaves the small labels out. Without `not n.fam`: 20 more captions on 3 of 95 rows (04, p_5, p_6). Not drawn, so its canvas is not known.

### 3. Low. The second drawing can raise, as in job 259 finding 1, but I could not reach it by the automatic choice
`vendor/diagram/__init__.py:125`. The larger boxes can leave a ring without room, `layout_ring` raises "no room next to R7", and nothing catches it: "drawing failed", no svg.
Shown on made-up loops with the ring asked for by name: 8 of 417 ring drawings are lost only with captions, each with 26 branches or more. The automatic choice takes a ring only up to 4 branches on one step in my
sweep, and `draw()` never asks for a ring by name. No ring in any of the 95 rows.
Not a block. The guard is 3 lines and is in the variant of question 7. With it the ring is drawn without captions.

### 4. Low. A place badge touches a few names more on 4 other rows
| Row, view | Text | Part under or over the badge | Badge |
|---|---|---|---|
| p_18 first | the place line "Mitochondrion" under malonyl-CoA at R41 | 24% | on top |
| p_5 first and second | side label AMP | 10% | below |
| p_5 second | side label H2O | 31% | below |
| s_folate first | side label H+ | 4% | below |
| s_omega3 second | the place line "Endoplasmic reticulum membrane" | 14% | below |
"Place: from the pathway" badges cause all of them. No molecule or enzyme name is hidden. The mark was fixed on pool D, where no row has more.

### 5. Note. One molecule under two ids
No id is drawn under two names, and no caption joins two different molecules: copies are matched by entity id. But 9 pairs in 8 rows are one database record under two ids (g_3 UDP-Glc and UDP-alpha-D-glucose, g_20, g_63, g_78,
g_80, g_90, p_17 ceramide and ceramides, s_aba twice). Their captions say nothing about the twin. An old fault, not from this job.

### 6. Note. Two regulation-only copies
g_2 ascorbate (cytosol) and g_96 arginine (chloroplast stroma): only a regulation line touches the copy, so it has no line, while the other copies have. The code says so on purpose.

## The seven questions
1. **Is a caption ever false?** No: 0 of 1787 in both views. Not a wrong step, its own, a dashed one or one not drawn. Two molecules for one: no. One molecule under two names: finding 5, silent and not false.
2. **M4.** 9.5 px is right. `diagram.css:79` prints `.n .chip` at 9.5 px, and the caption is a chip. At 12 px my count also finds caption hits that are not there (5 in each view of pool D).
   **Readable:** yes at its own size, and the page shows the map unscaled with a scroll bar. It is the size of the place line already there. Contrast 4.8 to 1 in the light colours, 3.7 to 1 in the dark ones, a bit weak.
   When a 4200 px map is fitted to a 1900 px screen the line is about 4 px, not readable. The names are about 5 px then, so they are not readable either.
3. **M6.** Holds: no row of 95 over 1.10 in either view. The closest is s_heme, second view, 1.0998, so there is no reserve. 24 of the 95 rows are over 1.05 in the first view.
4. **The extra file.** Needed: nothing else sets the `captions` flag, and the style must be chosen before the boxes grow. I did not rerun the coder's trial without it. Smallest way: nearly, see question 7. The ring fault: finding 3.
5. **Time**, seconds, one run each, by steps in the file:

   | Row (steps) | old | new |
   |---|---|---|
   | p_5 (139) | 89 | 119 |
   | p_17 (109) | 37 | 55 |
   | p_6 (89) | 66 | 78 |
   | p_4 (89) | 5.5 | 9.9 |
   | 24 (85) | 1.3 | 1.7 |
   | g_3 (84) | 9.7 | 18.9 |

   44 rows of pool D 219 to 265, the 51 others 677 to 841. About a quarter more. The cost is one more whole drawing. It shows most on big rows, where only one style is tried: up to twice the time. Not a block.
6. **Useful or noise?** Useful. Of 1089 captions only 2 name copies already joined by a drawn transport, and only 171 have every other copy within 400 px. So I see no general rule that would cut much.
   Most in a row: p_17 87, s_heme 45, s_carotenoid 39. It grows with the molecules drawn, about one line in each box concerned.
   The weak ones are hubs: 150 captions end in "+N more" (ceramide "R20, R26, R27, +11 more"). The three named are the lowest numbers, not the nearest or the main route's. Better later: main route steps first.
7. **Size.** One second drawing with both flags replaces two, inside a `try` that keeps the first drawing: 8 lines instead of 11 in `_draw`. Tried in a scratch copy (`s/mkvar.py`) on 12 rows: 11 svg byte equal, g_3 differs because labels
   that touch only a text move too. It holds the ring of finding 3. It saves lines, not much time. `CAP_H` and the corner radius must stay. The tests are small.

## Lines, tests, merge
| | added | removed |
|---|---|---|
| `t2pw_slim/` | 42 | 3 |
| `tests/` | 45 | 0 |
`tests/unit`: 724 passed, 0 survivors. `slim/loop` stands at `0b04d025` and is an ancestor, so the merge is a fast forward without a conflict.
No `t2pw` import, no environment read, no mocks, no name or id added for a row. `render.py` has 4006 lines, vendored, which `slim/RULES.md` allows. No worktree file changed by me.

## Against the report
The coder's M1, M4, M5, M6, times and unit count are right. Left out: how many molecules in several places get no line and that the legend is silent on it (finding 1); what the currency rule does to purine and pyrimidine (finding 2);
the second drawing that can raise (finding 3); that big rows take up to twice as long.

## Not checked
- M2 and M3, by others. If the legend line changes, the pictures the readers saw differ from the merged drawing in that one line.
- The coder's trial without the extra file. The 10 rows of the read folder as pictures. I looked at three crops: 22, p_17, p_18.
- The one line in each view my check could not follow. Drawings outside Windows, where another font is used.
- Rows of runs made after today's base.

## For the product owner
Nothing that stops the merge. Open for the next job: should a copy that only dashed steps touch name the one confirmed copy (finding 1, wider repair)?
