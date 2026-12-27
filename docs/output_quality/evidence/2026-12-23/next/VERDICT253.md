# Job 253, code review (AI-made)

**Part 1 (`668c3f29`): APPROVE.**
**Part 2 (`106aabf5`): REQUEST CHANGES.** Names on the map get covered and cannot be read (finding 1). Three smaller things to mend with it (2 to 4).

Own scripts and outputs: `C:/t/slimfetch/j253rev/s/`, `ov.txt`, `ov2.txt`, `joins.tsv`, `small1.tsv`, `weak.tsv`, `md_*.json`. Trees are `git archive` copies in `trees/`.
No live KEGG request, no model call. I ran 130 saved rows (30 lines of `j247/list.txt`, 100 of `plant/p3/runs`). 49 of them the coder did not name.

## Counts, from my own scripts
Made before I read RESULT.md, but for the `orient()` and told route lines and the unit tests, which came after. I had seen the coder's outputs `cmp_p1.txt` and `cmp_p2.txt` early on.

| | Part 1 against loop | Part 2 on part 1 |
|---|---|---|
| Steps gained / lost / turned / status changed | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| SBML bytes changed, 130 rows | 0 | 0 |
| `orient()` output, `map_drawn` set aside, 130 rows | not touched | 0 differ |
| Molecule at a step missing from the model, 130 rows | 0 | 0 |
| Molecules made small, coder's 81 rows | 40 in 15 rows | 349 in 68 rows |
| the same, 49 rows he did not name | 12 in 3 rows | 87 in 15 rows |
| Joins of `route._links` lost, 130 rows | 0 | 0 |
| Told route molecules made small, 130 rows, every told route | 0 | 0 |
| Model of a file without `map_drawn` | - | equal to part 1 in 130 of 130 |
| Drawn rows: pairs of boxes that overlap | 1 to 1 (18 rows) | **6 to 33** (75 rows, parts 1+2 against loop) |
| Drawn rows: names covered by more than half | 2 to 1 | **5 to 23** |

The coder's numbers are right where we counted the same thing.

## Findings, part 2

### 1. High, blocks. Side labels cover each other, and some names cannot be read
`vendor/diagram/render.py:421-429` (what goes small) with `unoverlap` at `render.py:2973`.
A name counts as covered by a box painted later. Default view.

| Set | Box pairs, old to new | Names touched | Names covered over half, old to new |
|---|---|---|---|
| `read/`, 10 rows | 0 to 6 | 1 to 12 | 1 to 4 |
| `read1/`, 10 rows (part 1 only) | 1 to 1 | 4 to 3 | 2 to 1 |
| all 75 rows I have in both trees | 6 to 33 | - | 5 to 23 |

In `read/` (counted on the coder's own SVGs, my redraw of 3 rows was byte equal):
- 10 (line 05): R3 "Lipoyl-carrier protein E2" 99% covered and "Acyl-carrier protein" 100%, both under labels of R4.
- 04 (line 10): R13 "2 e-" 100% and "2 H+" 79%, under Diphosphate of R14. "2 S-Adenosyl-L-methionine" 16%.
- 08 (line 06): R5 "2 Oxidized adrenal ferredoxin" 36%.
- 03 (g_81): one covered H+ of the old map is gone. This is the one row of 75 that got better.
Outside `read/`: g_42 goes from 1 lost name to 10 (NADPH, NADP+, water, oxygen), line 15 from 0 to 4 (R11 H+, diphosphate, NADP+; R21 water),
lines 16 and 30 from 0 to 1. More covered names in 10 of 75 rows, fewer in 1. I looked at the pictures of lines 05, 10 and 15: the names are not visible.

**Is M7 still true?** In the SVG file yes, 0 missing. On the page no. `svgcheck.py` reads `data-ent` marks and cannot see a covered name. The brief asks for
"a side label at its step, still named". A name under another box does not meet that. It blocks part 2.
Why: more and longer labels now hang under each step, and `unoverlap` tries one sideways move for two side labels, then gives up.
Fix: two side labels must never end on each other. Pass: over the rows above, no more overlapping pairs than the loop.
I tried the smallest form in a scratch copy (also try to slide the label up or down by 10 to 50 px, one line). On the 12 worst rows names lost by half
went 23 to 11, loop 5. It helps and is not enough: line 05 is unchanged and line 11 got worse. So the room for the labels must be settled in the layout, or a step
whose labels find no free place keeps its old drawing.

### 2. Medium. A KEGG that does not answer is asked again for every step, before the work that matters, and nothing is said
`build/orient.py:200-219`: `except FetchError: continue`, a failed map is not remembered, no note. Called first, at line 226.
Replay with a fetcher that fails every KEGG request (`s/kg.py`), asks made by `orient`, old to new: line 08 13 to 79, line 24 2 to 75, g_10 10 to 80.
Median over the 30 lines 2 to 21, over the 100 plant rows 1 to 6. One ask that times out costs up to 4 tries of 30 s plus 7 s of pauses, so line 08 could wait about
2 hours more (worked out from `http.py`, not run). No note tells that the drawing data is missing.
Fix, about 3 lines: stop at the first `FetchError`, keep what is known, add one `pw.note`, and call it after the turns.
A refusal (403) is safe: the gate waits at most 480 s for the whole run, then answers without asking.

### 3. Medium. Merged with job 251/254, `out/drawing.py` has 401 lines, over the limit
See question 6. Fix: move `_off_map` (`drawing.py:59-76`) to its own small file, as 251 did with `onebox.py`.

### 4. Low. The same molecule under another KEGG id goes small though the map draws it
`drawing.py:75-76` compares ids only. g_24 R13: D-fructose is C10906 in the file, the map draws C00095, so fructose goes small at sucrose synthase.
g_70 R13: aspartate C16433 against C00049. In 11 of 436 links the map draws an id that nothing in the step carries, 2 of them clearly this.
Fix, one condition: when the map draws an id no participant has, nothing is known and the step stays as it is.

## Notes, not blocking
- Part 2: `drawing.py:74` `ids[0]` raises IndexError on `main_route` `{"routes": [[]]}`; line 231 of the same file accepts that form. `route.choose` never
  writes it as far as I read, so not reachable today. Add `if ids`.
- Part 1: "Renal phosphate transport", "Cellular phosphate homeostasis" and "Mitochondrial proton pumping" no longer count as about phosphate or H+, so it goes small
  there. No title in the 130 rows is like that.
- Part 1: `is_subject` has one caller, `render.py:202` (`ent_family`), drawing only. Steps and status cannot change. Confirmed.
- All 52 links part 1 makes small are water, H+, phosphate or diphosphate. A molecule with carbon stays big on each side. None is an intermediate.

## The seven questions
1. **Overlap.** Table above. Part 1 adds none. Part 2 takes `read/` from 0 to 6 pairs. It blocks part 2.
2. **M7.** True in the file, not true on the page.
3. **Thyroid.** The cached map file draws one main pair per reaction. R03539 is drawn tyrosine to monoiodotyrosine and R03973 monoiodotyrosine to diiodotyrosine, so iodine
   and iodide are left out as KEGG leaves out any co-substrate. R03953 is drawn diiodotyrosine to T3, so the other half, monoiodotyrosine, is left out. It went small only at R20,
   a dashed step. At R4, the confirmed coupling step, the join guard kept it big.
   - Monoiodotyrosine is not a rare miss. The guard counts only joins of two confirmed steps. Same shape: beta-alanine at dashed steps (line 26 R25, g_36 R27 and R33),
     O-succinylhomoserine (g_94 R10), succinyl-CoA (line 23 R25). General guard: a molecule KEGG draws for another step of the pathway stays big where a
     shown step makes or uses it. Tried on paper: 81 of 436 links come back, mostly acyl-carrier protein. Limited to dashed steps it is about 17. Not needed for approval, M3 passes without it.
   - Iodine is a rare miss. No step in that file makes "Iodine" (another step makes "oxidized iodide"), so nothing marks it as an intermediate. No general guard finds it.
4. **The 11 and 27.** Same numbers here. No confirmed chain came apart. The 11 are water, H+ and phosphate. The 27 are acyl-carrier protein (21), L-glutamate (2), myo-inositol (2)
   and tRNA(Glu) (2): each comes back from a later step and is used again, and the main molecule still joins the steps. In the 49 other rows: water twice in part 1, glutamate once in part 2.
   Groups of confirmed steps joined by a big box rise by 1 in 8 of the 81 rows and in line 02, by 2 in line 30, by 5 in line 17. All through shared co-products and carriers (peroxide, alanine,
   formate, ferredoxins, water). Not told by the report: 32 joins with a dashed step also go, a few through a real intermediate (point 3).
5. **KEGG on a cold cache.** Extra different requests, from code and saved rows: median 2 map files and 4 reaction records on the 30 lines (most 12 and 12), median 1 and 2 on the
   100 plant rows (most 15 and 33). At one request per 0.5 s that is about 3 s for a usual run and under half a minute at the worst. Most records are likely held already from
   earlier stages (not proven). All go through the run's one fetcher and the one gate. Refusal: bounded. Timeout: finding 2.
6. **Merge.** `git merge-tree` with b43e774d: `drawing.py` and `render.py` merge by themselves. One text conflict in the note of `vendor/__init__.py`. Result `drawing.py` 401 lines with
   both parts, 377 with part 1 only. Merged copy: 4 rows draw, and the unit tests pass but for one that also fails on an archive copy of the loop. `slim/fetch-j251` has since moved to
   4679db25 (job 256); same conflict, same 401. Nothing else in the diff to delete.
7. **Unchanged.** Yes for all four: SBML, steps, status, and an old file without `map_drawn` draws as part 1 does.

## Lines and tests
| | `t2pw_slim/` | `tests/` |
|---|---|---|
| Part 1 | +20 -5 | +30 |
| Part 2 | +59 -3 | +34 |
Unit tests on the worktree: 712 passed, 0 surviving processes. No mocks, no `t2pw` import, no environment read. Files as the brief lists. No name or id added for a row:
the `INORGANIC` and `CARBONLESS` lists are chemistry and general. The test class `Files` is a stand-in fetcher on literal text; close to the "no fake replies" rule, main session to judge.

## What the report left out
The overlaps. The repeated asks when KEGG fails, and that nothing is noted. The number of extra requests. The 401 lines after the merge with 251. The 32 joins with dashed steps. The id twins.

## Not proven
- That a reader is hurt by the covered names more than helped by the rest (M4 is with others).
- The share of real intermediates on the rows nobody labelled. The labels cover 10 of 68 rows for part 2.

## Not checked
Live KEGG behaviour. The labels and the reading by eye (others do them). Row 25, g_51, g_76 and g_42 lack one cached map file each. 21 of 130 rows have no drawn list and show nothing about part 2.
Of the 83 rows where part 2 acts, 8 were not drawn: g_1, g_4, g_5, g_9, g_12, g_14, g_17 and g_36. For 10 of the 75 I used the coder's drawings.

## For the product owner
Nothing. Part 1 can merge alone. If part 1 alone is merged its marks M3 and M5 are the ones that count.
