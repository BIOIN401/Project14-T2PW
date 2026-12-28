# Verdict, job 273 part B, commit b2044add on slim/fetch-j273 (2026-12-27, AI-made review)

**APPROVE** for the diff. The brief still needs its "which map is easier" reading before a merge.
Merging also has one wording choice open (finding 1): the brief fixed those words, so it is not the coder's fault.

No step, pathway.json or SBML changes: gained 0, lost 0. Nothing to label.

## Findings
None blocks.

1. **Untrue legend words on some "longest chain" rows.** `out/mainroute.py` line 12: "main route, as in the text: the longest chain of confirmed steps".
   6 marked rows say it. On 2 of them I found a longer chain of confirmed steps over the code's own links:
   sc_p_30 tells 4 steps (r15 r16 r19 r7), and r18 r15 r16 r19 r7 is 5. sc_s_spermidine tells 6, and r14 r1 r16 r15 r9 r7 r8 r6 is 8.
   sc_p_17 tells 9 of 73. A search cut short found 27, but I did not check that path by hand. The other 3 rows are true.
   Cause: `describe.py` lines 53 to 70 take the longest of the SHORTEST paths, and prefer one that makes the title molecule.
   description.md already makes the same claim (`describe.py` line 292). The map now repeats it where the longer chain can be seen (R18 into chorismate on sc_p_30).
   Smallest fix: words such as "a chain of confirmed steps picked by code, no model order", in both places. The brief settled the words, so the main session decides.
2. **Note: a partial miss is silent.** If the tags change shape, the legend row is still added and no problem line is written.
   Proved on sc_p_35 with altered input (`edge.py`): attributes swapped gives 7 marks instead of 14; pills not found gives 0 marks and still a legend row.
   Today's renderer cannot write such a file: 0 misses in 150 pool views and in 314 forced views. The unit tests use literal tags, so they would not see a renderer change.
   Smallest fix, about 2 lines in `_view`: raise when a route step has no pill or fewer than its marked lines. `draw()` already catches it, keeps the plain map and reports it.
3. **Note: 11 marked rows store two main routes.** The text says "has two main routes", the map marks the first only, and the legend says "main route, as in the text".
   Rows: 05, 07, j221_w05, j221_w06, j224_a_fresh24_219, j224_b_fresh24_219, j233-one_fresh24_207, rn2_w05, sc_p_9, sc_s_b6, sc_s_farnesene.
   The brief asked for this and overview.svg does the same. sc_p_9 leaves 8 steps of its second route unmarked, and row 07 leaves 7.

## My numbers (own scripts in this folder)
| Check | Result | Script |
|---|---|---|
| Rows with a map / marked / views | 213 / 106 / 150 | mine.py |
| Route steps marked, against overview.svg | 858 of 858 | mine.py |
| Step sides with a marked line and box | 1716 of 1716 | mine.py |
| Lines, pills, boxes, badges marked off the route | 0 | mine.py |
| Line bridges marked | 1011, each on a marked line, none missing | mine.py |
| Every old element compared with its new one, attribute by attribute | 0 moved or changed beyond class, arrowhead, caption, legend and canvas height | mine.py |
| Legend, canvas | +24 px each in all 150 views; the new row is at least 20 px under the text above it, 267 px or more free on its right | mine.py, words.py |
| Panels under the legend | 51 move as one group by 24 px | mine.py |
| Rows with no "Main route" part | 107, all byte equal; 6 of them store one step only | mine.py |
| Strip captions | 37: 11 kept, 26 blanked (21 "main chain", 5 "longest chain") | mine.py, edge.py |
| Real `draw()` with the worktree, from the source pathway.json | 43 rows (12 reading, 31 others): SVG, SBML and overview equal byte for byte, html views the same | real.py |
| Text route equal to marked route, same order | 106 of 106 | words.py |
| Selfcheck on marked rows | 2606 old, 2606 new, no new message | words.py |
| Forced styles: bands, cell, spine, 3 tiers, ring | 47 rows, 314 views, 46962 elements, 0 wrong | styles.py |
| Unit tests | 729 passed, 0 surviving processes | unit/ |
| Map-only reading | **12 of 12 right**; the 12 pictures are the new side | score.py |

The 12 reading rows are all in `mine.py` with 0 errors.

## The questions of the task
- **Diff.** Small and general: no name, id or row. It calls the same `route_steps` and `chains` as overview.svg. All files are under 400 lines and nothing new reads the environment.
- **Failure paths.** No legend group, or a malformed `main_route`: it raises, `draw()` keeps the unmarked map and adds a problem line.
  No route, null routes, unknown ids, no reactions: same bytes. One unknown id among good ones: the known steps are marked and the text agrees.
- **No chain picture:** same bytes. **One-step route:** row 09 and j221_w12 are marked right.
- **Toggle:** 44 rows, both views right, both sizes grow. **Ring:** no pool row draws one; 4 forced ring views are right. **Wrapped spine, "also at" captions:** right.
- **Blanked captions.** All 26 are fair: the strip holds other steps or misses a route step. The 11 kept hold exactly the route.
- **Boxes.** Every marked box joins the route at a step it touches. A molecule drawn twice is marked at the drawings the route uses.
- **Colour.** Clear of molecule, activation, inhibition and database-added (distance 49 or more, both schemes, usual sight).
  The nearest is the nucleic acid outline (55 light, 41 dark). With red-green colour blindness it comes near the protein outline (22 light, 8 dark).
  In grey the hue tells nothing. The 4 px line against 1.5 px and the filled pill still tell the route apart.
- **Sources.** No route line or route box in the pool is database-added, so the rose mark is not covered today. If one were, its "+" disc stays and the rose outline goes.

## Size
`t2pw_slim/` +123 -0 (mainroute.py 118, drawing.py 5). `tests/` +36 -0.
Could go: the bridge recolouring is about 26 lines and is needed, since the bridge is painted over the line. Nothing worth cutting.

## What RESULT.md left out
- The two-route rows as a count (it names only sc_p_9), and that "longest chain" is untrue on some rows.
- The silent partial miss. All its counts agree with mine.

## Not proven
- sc_p_17: whether a chain longer than 9 holds up step by step.

## Not checked
- "Which map is easier" (j273read, still at work, not opened beyond its picture files).
- The route labels of part A. Firefox, Safari and print. Real rows with a ring.
- Order: I saw the first lines of the coder's check.json totals before my own script ran. My script takes no number from it.

## For the product owner or the main session
- The words of finding 1, and whether a second main route should be marked or named in the legend (finding 3).

# Second look: 15d771f8, the fixes for findings 1 and 2 (2026-12-27, AI-made)

**APPROVE holds for 15d771f8.** Only b2044add..15d771f8 was read, then a scratch merge with `slim/loop` at cf14824e (272 and 275 in).
"Which map is easier" was read by others: new in 12 of 12, as told to me. I did not check that key.

| Question | Result | Script |
|---|---|---|
| New legend words true on the six rows | yes on all six: every step confirmed, each joins the next, `from` is "longest chain", so code picked it. j221_w12 is one step, so "chain" is loose there | fix.py |
| Raise on what I showed (sc_p_35, sc_p_30) | yes: line attributes swapped, pills not found, one route line gone in one view only | fix.py, fix2.py |
| A real `draw()` then | run with a scratch copy whose renderer writes the line attributes in another order: 0 marks, no legend row, no style block, the plain map byte for byte apart from that order, and the problem line "main route not marked: ValueError: no pill or line on the map for route step r9, r7, r8" | page.py, fix2.py |
| Anything else changed, b2044add's code against 15d771f8's | 213 rows: 207 the same bytes, 6 differ by the legend words only. No row raises | fix2.py |
| Element check again on the new output | 858 of 858 steps, 1716 of 1716 sides, 0 rows with an error | mine2.py |
| Unit tests on 15d771f8 | 731 passed, 0 surviving processes | unit/ |

**On the merged tree** (merges with no conflict): real `draw()` and `write_description()` on sc_p_30 (toggle, panel), 07 (toggle, panel, wrapped spine) and j221_w08 (plain).
- Page order is right: glance, route, "see below the full map", chain picture, marked map with its panel, then branches, where it stops, details.
- The page's map equals `pathway.svg`. One style block and one marker each. Against `slim/loop` alone, only the marks, the legend row and the captions differ (5 views, 0 errors).
- The toggle was pressed on the sc_p_30 page: the other view is marked, panel and lower text follow the new height, nothing overlaps.
- Unit tests in the scratch copy: 735 passed, 1 failed (`test_lookups.py`, PathBank names). It fails the same on `slim/loop` alone in such a copy: the test reads the repo root `data/` folder, and my copy holds `slim/` only. Run the suite again on the real merge.

**Left, none blocks**
- `describe.py` line 292 still says "The main route is the longest chain of steps in this file". That stays untrue on sc_p_30 and sc_s_spermidine, and now stands on the same page as the corrected legend. One line, in a file this commit did not touch.
- The raise does not look at the molecule boxes. With the box attributes swapped, lines and pills are marked and the boxes are not, with no message (sc_p_35: 10 marks for 14). Nothing untrue is shown, and today's renderer cannot write it.

Lines, b2044add to 15d771f8: `t2pw_slim/` +6 -1, `tests/` +9 -1.
Note: the coder's `j273/new` folder now holds the new words, so the comparison above used b2044add's own code, not that folder.
