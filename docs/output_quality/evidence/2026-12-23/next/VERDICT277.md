# Job 277 review: APPROVE

Commit 33ec25f2 on slim/fetch-j277, base cf14824e. Labels and judgements are AI-made. No blocking finding.
M8 is not judged here. Its pictures had a fault that hurts only the new side (finding 1).

## Own numbers (all 174 rows with a chain picture; 217 pool rows)
Pictures redrawn with each tree's own `svg()`: base = coder's old files 174 of 174, branch = new files 174 of 174, merged tree = new files 174 of 174.
Pages measured in Edge with playwright (`meas.js`, `sum.js`), page exactly 1366 x 768, once with a scroll bar (1351 px left) and once without.

| Mark | Mine | Coder |
|---|---|---|
| M1 content past the page edge at 1366 | 0 (old side 153 rows). Also 0 at 1000 and 1920 | 0 |
| M2 steps, order, step text, side words, boxes, prose, ring mark | 0 rows changed. Prose compared without blanks: j224_b_dev24_120 and p3_g_3 only break a name at a hyphen | 0 |
| M3 rows with more overlaps | 0 (0 pairs before, 0 after) | 0 |
| M4 smallest print | 12.47 px at 1366, 14 px at 1920 as before | 12.24 (its page was 1342 wide) |
| M5 height, new / old | median 0.915, max 1.381 (row 22), none over 1.45 | 0.898, 1.356 |
| M6 first main route row on the first screen | 102 of 106 before, 102 after, none lost | same |
| M7 pathway.svg, json, SBML, description.md | same bytes: 6 real write_outputs rows (slim/loop against merged); 864 files of the pool pages (there the svg, json and SBML are copies, so only description.md is evidence) | 3 rows |
| M9 unit tests | wt253 732 passed; merged tree 741 passed; 0 survivors | 732 |

The two sets of numbers differ only because the coder's page was 1342 px wide, not 1366. No mark changes.

## Is the picture cut at the bottom on the real page? No
- On pathway.html the img stands whole in its box in 174 of 174 rows at 1366, 1000 and 1920. Its scroll box does not scroll either way.
- The svg's own height ends at least 38 px below its last word or box in every row (37 before).
- sc_p_5, 16 and 17 seen with my own eyes at 1366: last row whole, then a blank strip, then the map (`shots/bottom_*.png`).
- Cause: `shots.py` measures the bottom with a scroll bar (picture 1319 px wide) and shoots without one in a slightly wider page
  (picture 1343 px wide, read from the reader's own crops). The picture is then 1.8% taller than the crop. Content cut: sc_p_5 about 62 px, 16 about 8 px,
  17 about 7 px. The other 7 rows lose no content. The old picture has a fixed size, so the old side is never cut.

## Findings
No blocking finding.
1. Note, the reading and not the code. `C:/t/slimfetch/j277/shots.py` line 53: the crop ends too early on the new side in 3 of 10 M8 rows. It works against the new side.
   Smallest fix: measure and shoot in one browser page. If a mark of M8 turns on sc_p_5, 16 or 17, those rows need new pictures and a fresh reader.
2. Note, not new. `overview.py` 296-299 (`_row`) and 344 (`chain`): "back to the first box (cycle): NAME" is one unwrapped line centred on the last box.
   When a ring fills its last row, the line passes the right edge and is cut. Made-up rings, same name, both trees:
   | First box | new, 3, 6 or 9 steps | old, 4 or 8 steps |
   |---|---|---|
   | Citrate | fits by 7 px | fits by 9 px |
   | Oxaloacetate | 14 px past | 12 px past |
   | S-Adenosyl-L-homocysteine | 60 px past | 58 px past |
   | a 43-letter name | 112 px past | 110 px past |
   So the fault moves from rings of 4 and 8 steps to rings of 3, 6 and 9. Of 174 rows one draws the mark (sc_p_3, 10 steps) and it fits.
   The name is also in the box above, so nothing is lost but the words. Smallest fix, in a later job: wrap the mark with `_wrap(mark, BOX, SMALL)` and count its lines in `below`.
3. Note. The picture now shrinks without a floor. Print falls under 11 px when the page is narrower than about 1200 px (about 8.6 px in a half-screen window of 960).
   Before, it kept its size and scrolled sideways. The brief asked for this.
4. Note. `tests/unit/test_j272.py` line 5 still holds the old img tag. The test passes and tests the right thing, since write_description only looks for the scroll box.

## Task points
1. Diff: right, small, general. No name or id added. Nothing else counts on four steps or on 1900: `describe.py` takes only `ends` from the module, `mainroute.py` (job 273) takes
   `chains`, `further` and `route_steps`, none of which knows the row length. README line 25 names no count and no width. `apart.py` line 18 has its own 1900, the list under the map, not this picture.
   Two single steps to a row: the second starts at 755.5 and ends at 1372.5 of 1481, so it fits.
   `overview.svg` opened alone at 800, 1366 and 1920 px: right proportion, no sideways scroll, last word reachable (sc_p_5, sc_p_3, 25).
2. Marks: the table above, all 174 rows, the 10 rows of rows.txt included.
3. Ring mark: finding 2. Yes it can run past the edge, and no, that is not new.
4. Merge onto slim/loop d28e7744: no conflict. Real write_outputs on slim/loop and on the merged tree, 6 rows (sc_p_3, 25, sc_p_35, sc_s_gibberellin, sc_s_taurine, sc_s_carnitine):
   no failure. Only overview.svg and pathway.html changed, and the page differs only by the style on the img. The route marks of job 273 are there in all 6.
5. j277read/scratch was not opened.

## Size
`t2pw_slim/` +6 -4, `tests/` +14 -1. overview.py 393 lines. No t2pw import, no environment read, no mock. Nothing to delete.

## Left out by the report
The ring mark; the print size under 1200 px; the crop fault in the M8 pictures. It does say its page was 1342 px wide.

## Not checked
M8. Firefox and Safari. Printing. Phones. A browser zoom other than 100%.
The numbers 19, 20, 22, 24, 25, 28 and 29 in the pool are places in `j247/list.txt`, not PathBank hold rows: I checked their paths before opening any page.
My first unit runs in the scratch clones failed one test (test_lookups) because the clone had no `data/` folder. The base failed the same way. With `data/` the merged tree passes all 741.

## For the product owner
Nothing.
