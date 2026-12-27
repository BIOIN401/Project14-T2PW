# Review of job 244: APPROVE WITH CONDITIONS. Marks: NOT met, nothing to build

All labels are AI-made. My causes were written in `MINE.md` before I opened RESULT.md. No model call, no live row, KEGG from cache only.

## The marks as written
| Reading of "one general cause in the choice or check" | wrong rows of the 12 (need 3) | fresh rows (need 2) | counted repair (need 3 to 1) | met |
|---|---|---|---|---|
| choose() shows the model only solid steps (right chain partly dashed) | 2: w02 w12 | 3: f01 f02 f05 | cannot be counted without a model call | no |
| the choice took the wrong chain though the right one is solid | 1: w04 | 1: f03 (2 with the coder's f11) | not counted | no |
| the start or end is not checked against the title | 1: w12 | 2 at most: f02 f05 | no solid stand-in in any of them | no |
| widest: our code changed the model's reply (check, fallback) | 3: w02 w04 w12 | 1: f07 | three repairs, none fits all three rows | no |

## Three causes or one
Not one cause of "the route is not checked against the title". The title is already in the question and in the prompt (`route.txt`, first rule).
Of the three rows only w12 names a molecule with a start or an end. "Sphingolipid metabolism" and "One-carbon metabolism" name none, so no title check would flag them.
In w02 and w12 no right solid chain exists, so a check could only refuse the route, not mend it.
They are three faults: w02, `check()` keeps the longest piece (`max(parts, key=len)`); w04, `_links()` takes S-adenosylmethionine and
S-adenosylhomocysteine for currency; w12, `choose()` puts the longest chain in place of the model's "no route".
Taken as one they still miss the fresh mark by one row.

## The 7 rows not called right by both, mine beside the coder's
| row | record I read | mine | coder |
|---|---|---|---|
| w02 | KEGG M00094, M00099, M00100 | held, R20 dashed; check() also dropped R1 R2 R19 | same |
| w03 | KEGG R07498, M00101; readers' UniProt and Reactome notes | backwards, R10 R11 | same |
| w04 | KEGG M00035, readers' WP241 notes; R33 R38 R34 R28 all solid | choice; check() also cut the ring | same |
| w06 | readers' WP5423 notes | steps not in the file | same |
| w07 | readers' WP5333 notes | steps not in the file | same |
| w09 | readers' WP5219 notes | steps not in the file; R2 dashed | same |
| w12 | readers' WP2230 notes, KEGG R08585 | held, R7 R12 R10 R14 dashed; fallback told R11 | same |
Counts: not in the file 3, partly dashed 2, backwards 1, choice 1. 7 of 7 agree.

## The 12 fresh rows
| row | record I read | mine | coder |
|---|---|---|---|
| f01 pterin | M00126 | partly, dashed (R20 R21) | same |
| f02 phytanic acid | Reactome R-HSA-389599 (saved list) | partly, dashed (R1 R4) | same |
| f03 sulfate, sulfite | R-HSA-1614517, R-HSA-174362 | partly, choice (solid R8 left out) | same |
| f04 anthocyanin | UniProt P51102, M00138 | first right; after the report and P51102: partly, not in the file | partly, not in the file |
| f05 phaseic acid | M00372, R07576 | partly, dashed (R5) | same |
| f06 butyrate | R03026, M00087 | partly, backwards (R13) | same |
| f07 acetaminophen | R-HSA-9753281 | partly, two names (NABQI, NAPQI) | same |
| f08 retinol | R-HSA-5365859 | right | right |
| f09 epoxysqualene | M00101 (FPP to epoxysqualene) | right, now read | right, unverified |
| f10 glucarate, galactarate | UniProt P23522 (step 2 of 3), P0ABQ2 (step 3 of 3) | partly, not in the file: stops one step before D-glycerate | right, unverified |
| f11 spermidine | M00133, UniProt Q9ZPF5, P46637 (agmatinase in Arabidopsis) | right | partly, choice |
| f12 vitamin B6 | R-HSA-964975 | right | right |
Mine: right 4, partly 8 (dashed 3, not in the file 2, choice 1, backwards 1, two names 1). The two rows we differ on move no mark.

## The counted repairs, labelled by me
| repair | names changed | mended | improved, still not right | no gain or unclear | broken |
|---|---|---|---|---|---|
| A keep the part with the model's start | 2 (4 routes, counted by route) | 0 | 1 (w02) | 0 | 3 (fatty acid 30 steps to 2, twice; other sphingolipid run 3 steps to 2) |
| B no route when the model gives none | 1 | 0 | 0 | 1 (w12: describe() would still tell R11) | 0 |
| C a turn-back is no join | 4 | 0 | 0 | 0 | 4 |
| E, mine: a molecule both steps share joins them | 4 | 2 (phylloquinol, pyrimidine reach their product) | 1 (w04, the whole ring) | 1 (uracil) | 0 |
| D, mine: tell all the model named, gaps marked | 18 | 10 | 2 (w02, w04) | 5 (w03, uracil, glycine and serine, retinol, trehalose) | 1 (taurine) |
D mended: NAD (M00912), fatty acid (M00082), bile acid (M00104), galactose (M00632), spermidine (M00133), butyrate (M00087), acetaminophen
(R-HSA-9753281), phylloquinol, pyrimidine, androgen (last three by the file's own steps only). The other sphingolipid run is counted with w02 under one name.
If every unclear one is held against D it is 10 to 6, under 3 to 1. D covers w02, w04 and f07: 2 and 1, so the marks stay unmet. Scripts: `cuts.py`, `said.py`, `e.py`.

## Findings
None blocks: nothing is built.
1. The report says the widest reading covers 0 fresh rows. It is 1. In f07 `check()` dropped the model's right first step R6. Fix: correct the line.
2. Repair C and the "turn-back" list in count.txt rest on an empty set. `outs[b] <= ins[a]` is true when `_links()` left b no product:
   w04 R28, pyrimidine R27, phylloquinol R12 are not turn-backs. Only glutathione is, and that ring is right. Repair C says nothing about turn-backs.
3. The report says 22 replies were changed or emptied, "not all read". I read all 22. In most the model's reply was fuller than what we told. The report left that out.
4. The report does not name its own largest cause in the choice: only solid steps are shown. It covers 2 and 3, one row short.
5. Limits broken by the coder: see below.

## The scan and job 226
- `scan.py` read every pathway.json under C:/t/fast and C:/t/slimfetch. 27 files under C:/t/fast/j226 were parsed whole.
- `routed.json` still keeps seven fields for them: name, organism, path, file time, number of routes, who chose, number of steps.
- No label and no key: the script opens only pathway.json. A build name yes: the paths hold the folders `new` (21) and `new_rep` (6). The scan also printed these.
- Row ids have the shapes p, a and h with a number. If h means hold, hold files were opened as well. I cannot tell without opening j226.
- No count includes them: 0 of the 270 rows of counted.json, 0 of their 23 names among the counted or fresh names.
- The five printed lines of list30.txt appear in no script or output of the folder. Only RESULT.md says so, so what they held cannot be confirmed.
- "read10 and new30 were not opened" is not proved: the scan's pattern covers C:/t/slimfetch/read10 and records only files that have a route.

## The fresh draw
Seed 244 gives the same 12 of 70 again. File per name is by rule (model route first, then newest). 18 names left out as tuned in job 215.
One choice by hand: six near-double names, all of which existed, typed in after the names were listed. It is stated in the report. An earlier draw cannot be ruled out from file times, but the seed was fixed in the brief.

## Checks
Route, describe, shape and prompt files unchanged 1bb231c9 to cb5d9c7f. 121 of 121 replays match, counted.json byte for byte. repair.txt identical.
Repo lines 0 added, 0 removed. Unit tests 696 passed, 0 surviving processes in every run.

## Not checked
w01 w05 w08 w10 w11 (both readers right). WikiPathways files were read through the readers' notes, not again. The saved Reactome lists were not fetched again.
A slip of mine: I printed the first three lines of hold10.txt, cut to 20 characters (set id and part of a name). No hold row was opened.

## For the product owner
May the main route run through a dashed step, marked as such? That is the largest cause here (w02 w12 f01 f02 f05). It needs its own job, own marks and model calls.

## Conditions
1. Correct finding 1 in RESULT.md and add findings 2 to 4. 2. Record the j226 breach where the job 226 readers' blindness is judged, and take the 27 rows out of routed.json.
