# Job 227 review: overview.svg as a plain chain

Reviewed: d80ce0fd, 674e0ee5, 2384daed on ac02722d, in C:/t/slimfetch/wt227. The parts taken from job 225 were read as new code.

## Final verdict after the repair (ee1f8e9f): APPROVE. See "Repair" at the end.

## First verdict, on 2384daed: APPROVE WITH CONDITIONS
1. Finding 1 is fixed before the merge (a step's amount on a chain box is lost).
2. Mark 3 is reached. It is judged by the separate reader and is not judged here.

## Finding that blocks
### 1. The amount of a chain molecule is hidden, with no count (overview.py:90-100 `sides`, 145-150 `_side_lines`)
`sides` skips the participant drawn as a box and its `coef` with it. Side molecules keep theirs, so the step reads as a wrong equation.
- Saved case: set32_s_heme R3 is 4 porphobilinogen + H2O -> hydroxymethylbilane + 4 ammonia. The picture shows porphobilinogen, "+ H2O",
  "- 4 Ammonia". R2 shows one ALA and is 2 ALA. pathway.svg shows the pill "4x" there, so the two pictures disagree.
- Count, own script over the 28 rows: 10 of 375 steps, in 6 rows.

| Row | Amounts not said |
|---|---|
| set32_s_heme | R2 2 ALA, R3 4 porphobilinogen |
| set32_s_glutathione | R1 2 GSH, R3 2 GSH |
| set32_s_carotenoid | R6 2 GGPP |
| pb36_13 | R17 2 Ac-CoA, R3 2 trans,trans-Farnesyl diphosphate |
| p03 | R17 2 Ac-CoA, R3 2 trans,trans-Farnesyl diphosphate |
| b_dev24_104 | R1 2 Acetyl-CoA |

- The brief says nothing may be hidden without a count. The report calls that mark passed, because verify.py compares molecules and never amounts.
- Smallest fix: when the boxed participant's coef is set and is not 1, one more text line at that step, worded so it is not read as an extra
  molecule (for example "uses 4 porphobilinogen", "makes 2 GSH"). About 4 lines and one literal test.
- Effect on mark 3: order and chain do not change. Three of its ten pictures (p03, pb36_13, b_dev24_104) gain one or two text lines.

## Notes, none blocks
2. End box (overview.py:65-68). pb36_5 R55 ends in Fumarate and AMP is written as "- AMP". 1 of 30 route ends in the 28 rows. The description
   already says the same ("ends in Fumarate"): AMP is marked a side molecule in the file, so the cause is older than this job. The coder reports it.
3. A control character in a recorded place name is not cleaned (overview.py:136 `place_names`, no `clean`). My literal case wrote an overview.svg
   that is not well formed, with no note. No saved row has it: 152 of 152 parse. Fix: `clean(n)`, one word.
4. `Counter` is imported and not used (overview.py:9). Delete the line.
5. When the full drawing's title says "[ABSTRACT ONLY, needs PDF ...]", the overview's title does not.
6. Hover text (all enzyme names, all recorded places) does not work inside the <img> on pathway.html. The coder says so.

## Steps gained and lost
None. pathway.json, pathway.sbml and pathway.svg are byte for byte the same, so there is no step to label. Right 0, other pathway 0, repeat 0,
wrong 0, unclear 0; lost 0.

## Own numbers
| Check | Result |
|---|---|
| Saved rows read (held rows skipped) with a route of 2 or more steps, threshold left out | 152 rows, 906 steps, 2,331 side entries: 0 faults |
| ... order, each side entry and its name against pathway.json, dash, arrow heads, well formed | 0 faults |
| ... text wider than its box or gap, measured with the real Arial font | 0 |
| ... route breaks, dashed steps, turned steps | 0, 0, 0 |
| ... cycles | 1, pb36_3 (below the threshold): picture read, right |
| Overview present | 28 of 28 big rows, 0 of 20 small rows |
| Coder's 48 row pairs hashed again, 3 files each | 144 of 144 the same; pathway.html differs only by the <img> block |
| Own replay, base tree from `git archive ac02722d`, 5 big and 20 small rows | 3 files the same in all 25; html changed only in the 5 big ones |
| tests/unit through the wrapper | 693 passed, 0 survivors |

### Paths that no saved big row reaches (literal cases, edges.py)
| Path | Result |
|---|---|
| Break in the middle; a route step that is not in the file | two chains, and the sentence naming both steps |
| Cycle over the wrap; first step turned; all steps reversible; two cycles that share steps | right order, first box repeated, "back to the first box" |
| Line of three reversible steps, all written backwards | read the route's way, two heads each |
| Dashed step between solid ones | dashed line and "not confirmed" (picture read) |
| Same molecule twice on one side | the second is named at the step |
| Empty name, control characters in a molecule, enzyme or unknown enzyme id | drawn, well formed |
| Control character in a recorded place | not well formed: note 3 |
| One step repeated as a route | no overview |
| Web server on the saved heme row | page and overview.svg both 200, right type; order on the page: text, overview, full drawing |

## The time mark: PASS, settled
draw() gained only the unlink and write_overview, so those were timed alone, 5 times a row on all 48 rows, on the page the base tree wrote.
Worst single time 0.132 s (b_fresh24_208), next 0.094 s (pb36_5). The limit is 2 s.
Whole rows cannot show it: small rows, where the new code returns at once, moved by up to +12 s between two runs (dev24_110 42.9 to 55.0 s).
Five quick big rows, base and new in turn, 6 runs each, best time (s): heme 2.64 / 2.54, pb36_8 1.93 / 1.90, fresh24_215 2.87 / 2.74,
pb36_7 6.63 / 6.44, pb36_12 6.31 / 6.29 (base / new).

## Rules
No name or id added. No prompt touched. No mocks, no `t2pw` import, no environment read. overview.py 252 lines, drawing.py 371. run.py and vendor/ untouched.
Outside the brief: the order in which one enzyme name is picked (overview.py:120). It is general, and the report says so.

## Lines
t2pw_slim +262 -1. tests +100. README +1 -1. ERRORS +1 -1. Could go: line 9.

## Report against own numbers
Agrees on 28 of 28, 375 steps, order, bytes, 20 of 20, 693 tests, and at most 0.12 s for the overview.
Left out: the hidden amounts; the unused import; the saved cycle row pb36_3, which could have tested the cycle path (its "0 with a cycle mark" is for the 28 rows only).

## Not checked
Mark 3, its ten pictures and read11. No live run. Whole-row time of the slowest big rows. Whether each route is the right biology: job 215 chose
it, this job only draws it. Regulators are not on the overview; the brief does not ask for them.

## For the product owner
Nothing.

Scripts and outputs: C:/t/slimfetch/j227rev (check.py, edges.py, cost.py, ab.py, web.py, all.log, out/).

# Repair: ee1f8e9f (diff 2384daed..ee1f8e9f)

## Final verdict: APPROVE
Both conditions are met. Finding 1 is closed. Mark 3 was met by the separate reader (10 of 10, as the main session reports; not judged here).
That reading was of the pictures before the repair. It still stands: boxes and steps are the same in the same order in every row.

## Finding 1 closed
The new `amounts` (overview.py) reads the same participant that `sides` leaves to the box, on each side, after the step is turned the route's way.
- 28 rows: 10 amount lines on 10 steps, the same ten this review listed, each equal to pathway.json. No other step has one.
- All 152 saved rows with the threshold left out, 906 steps: 19 amount lines, 0 missing, 0 wrong, 0 extra. The expected lines were built from
  pathway.json as plain json, with no code of the branch.
- No saved step has one molecule in both boxes, so that path is a literal case: 2 A + W -> 3 A + Z says "uses 2 A" and "makes 3 A".
- Other literal cases: a reversible step turned round says "uses" and "makes" the route's way; a molecule listed twice (2 and 1) gives "+ A" and
  "uses 2 A"; an amount of 1 or none gives no line; 0.5 is said.

## Nothing else moved
| Check, old tree 2384daed against ee1f8e9f | Result |
|---|---|
| Boxes and steps in file order, 152 rows | the same in all |
| Text above each arrow and every side entry, 152 rows | the same in all |
| Text wider than its gap, or below the edge of the picture | 0 |
| pathway.json, pathway.sbml, pathway.svg, 48 rows against the base tree | 144 of 144 the same; pathway.html differs only by the <img> block |
| Overview step alone, 5 times a row on 48 rows | worst 0.126 s |

## The other changes in the repair
- "[ABSTRACT ONLY, needs PDF ...]" stands in the title exactly when the file has needs_pdf (152 of 152). Note 5 closed.
- The two-heads sentence stands exactly when a reversible step is on the picture (152 of 152). It was not asked for, it is general, and it helps.
- Recorded place names are cleaned: my literal case is well formed now. Note 3 closed. The unused import is gone. Note 4 closed.

## Can the grey amount line be misread?
Unlikely to break the chain. Read on set32_s_heme, b_dev24_104, pb36_13 and pb36_12 in png2. It is grey, in brackets, last under the arrow, has no + or -,
and names a molecule whose box touches that arrow. It is no box and no line, so it offers no other way to go.
One small thing, not a finding: the key at the top explains + and - but not this line.

## Merge with slim/loop 0e995759
`git merge-tree` gives tree 997fb241 with no conflict. Under slim/ the loop changed only ERRORS.md (row A155; this branch changes A213). The loop changed
no file in t2pw_slim/ or tests/. Unit tests on that tree, taken out to scratch: **694 passed, 0 survivors**.
A first run there had 1 failure in test_lookups.py. The cause was my scratch copy, which lacked the four PathBank name files in data/. With them
from the same tree it passes. The branch itself: 694 passed.

## Lines of the repair
t2pw_slim +25 -9, tests +14 -1. overview.py is 268 lines. Whole job: t2pw_slim +278 -1, tests +113.

## Still open, not blocking
- pb36_5 ends in Fumarate (note 2). The cause is older than this job.
- ERRORS A213 still says the reader's test is not run. The main session should update it when it merges.
- The pictures png/ of g_1, g_4 and g_17 are from before the title tag, as the coder says.

Not checked again: the web server and the edge paths outside this diff. The repair does not touch them. p03 in png2 was not opened.
Scripts: re_dump.py, re_cmp.py, re_lit.py.
