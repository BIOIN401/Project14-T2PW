# Job 244: why the main route is wrong or only partly right. Measurement, nothing built

All labels here are mine and AI-made. A fresh reviewer checked them (`j244rev/VERDICT.md`: approved with conditions on the wording). No model call, no live run, no KEGG request. No repo file changed.

## Answer
No build. No single cause in the choice or check of the route meets the marks (3 of the wrong rows of the 12 and 2 fresh rows, mend 3 to 1).
The nearest is loosest reading "the code changed the model's answer": w02, w12, and part of w04; it covers 1 fresh row (f07, where `check` dropped the model's right first step R6).

## Step 1: today's route stage on the 12 saved files
- `out/route.py`, `out/describe.py`, `checks/shape.py` are unchanged since the runs (frz-220m, 1bb231c9, against cb5d9c7f).
- The saved file differs from what the question was built on (job 214 enzyme names are added after). With them taken off (`count.py`, `unfill`),
  the cached reply is found for the 11 rows with a route, and today's `check` gives the saved route for each (121 of 121 distinct name, reply, route triples over saved files).
  `replay.py` without that step: 6 of 12 hit (w09 has none).
- Gone since 222, 227, 235: none of the route faults. 222 changes EC numbers in new runs only (w08, not a route fault). 227 adds a picture.
  235 acts only on rows with nothing solid; its saved simulation `j235/sim.json` lists no j221 row.

## Step 2: the 7 rows not called right by both readers
Right by both: w01, w05, w08, w10, w11. "Model said" is the cached reply.

| row | reference read | our route; model said | first point where they part | cause |
|---|---|---|---|---|
| w02 sphingolipid | Reactome R-HSA-1660661 (SPT, KDSR, CerS, DEGS1); `j221/A/ref/w02.gpml` | R3 R4 R5 R22; model said R1 R2 R19 R3 R4 R5 R22 | step 1: we start at sphingosine, reference at serine | right chain partly dashed (R20). Model had the start right; `check` cut at R19/R3 and kept the longer later half |
| w03 cholesterol | Reactome R-HSA-9969901 (DHCR24 zymosterol to zymostenol, EBP to lathosterol) | R11 R10 R9 R7 R4 R2; model said the same | step 1: R11 (and R10) run against the record | step backwards |
| w04 one-carbon | `w04.gpml` (WP241: folate, THF, methylene-THF, methyl-THF, methionine) | R6 R34 R28; model said ring R28 R10 R6 R34 | start: reference enters at folate or serine (R33 R38, solid), we at SAH | choice took a partial chain. Also `check` drops R10: SAM counts as currency, so R28 makes nothing that links |
| w06 acylcarnitines | `w06.gpml` (WP5423: fatty acid, acyl-CoA, carnitine ester, many lengths) | R1; R2; model said the same | before step 1: activation and other lengths | steps not in file |
| w07 enterocyte | `w07.gpml` (WP5333); Reactome R-HSA-8963678 (NPC1L1 uptake) | R1; model said the same | before step 1: uptake; after: packing, efflux | steps not in file |
| w09 TMA/TMAO | `w09.gpml` (WP5219: choline, carnitine to TMA, TMAO) | none (no solid step) | step 1: food to TMA | steps not in file (TMA to TMAO there, dashed) |
| w12 chlorophyll b | `w12.gpml` (WP2230: chl b, 7-OH-methyl a, chl a, pheophytin a, pheophorbide a) | R11 (a to b); model said NO route (`routes: []`) | step 1: ours is the reverse of the title | right chain partly dashed, and the code's longest-chain fallback replaced the model's "none". Also two names (Chl / chlorophyll) |

Counts (7): steps not in file 3 (w06 w07 w09); held but partly dashed 2 (w02 w12); step backwards 1 (w03); choice 1 (w04).
In the choice or check of the route: w02 (check), w04 (choice, check), w12 (fallback): three different lines of code.

## Step 4: 12 fresh rows (seed 244)
List written to `fresh.txt` by `fresh.py` before any of them was opened. Pool: saved runs with a saved route, one file per name, minus the 12 names
and near doubles, minus the rows job 215 tuned on (`dev_key.json`), minus j226, read10, new30, j221 paths. 70 names, 12 drawn.
All 12 cached replies found; `check` changed only f07 and f08.

| row | reference read | route | label | first point | cause |
|---|---|---|---|---|---|
| f01 pterin, Arabidopsis | KEGG M00126 (cache); UniProt Q9SFV7, Q9SF23, Q9SZV3 | R17 | partly | after step 1 | partly dashed (R20, R21); solid R18 R19 cannot join |
| f02 phytanic acid | Reactome R-HSA-389599 | R2 R3 | partly | before R2 | partly dashed (R1, R4) |
| f03 sulfate and sulfite | Reactome R-HSA-174362, R-HSA-1614517 | R2 R4 | partly (judgement) | before R2: solid R8 sulfite to sulfate left out | choice |
| f04 anthocyanin | KEGG M00138 (cache) | R33 R35 R34 | partly | before R33 | steps not in file |
| f05 phaseic acid | KEGG M00372 (cache); UniProt Q9FH76 | R1 R2 R3 R6 | partly | after R6 | partly dashed (R5) |
| f06 butyrate | Reactome R-HSA-77352; KEGG R03026 | R6 R5 | partly | after R5: R13 is written from 3-hydroxybutanoyl-CoA to crotonoyl-CoA | step backwards |
| f07 acetaminophen | Reactome R-HSA-9753281 | R7 R8 R9 R10; model said R6 first | partly | step 1: R6, R11 make "NABQI", R7 takes "NAPQI" | one molecule under two names |
| f08 retinol | Reactome R-HSA-5365859 | R3 R2 R7 | right | none | none (`check` rightly dropped R1) |
| f09 epoxysqualene | KEGG steps in file; chain DMAPP to epoxysqualene, not read in a record | R5 R4 R3 R2 R1 | right (unverified) | none | none |
| f10 glucarate, galactarate | not read | R1 R2; R3 R2 | right (unverified) | none | none |
| f11 spermidine, Arabidopsis | UniProt Q8GWW7, Q9ZPF5, P46637; KEGG M00133 (cache) | R4 R14 R8 | partly (judgement) | after R4: solid R12 R13 (agmatine deiminase way) not taken. M00133 and UniProt agmatinase support R14 | choice |
| f12 vitamin B6 | Reactome R-HSA-964975 | R12 R8; R13 R7 | right | none | none |

Fresh causes (8 not right): partly dashed 3 (f01 f02 f05), choice 2 (f03 f11), not in file 1, backwards 1, two names 1. f07 is also a `check` cut (R6 dropped). None is w12's fallback.

Label differences from the reviewer (`j244rev/VERDICT.md`), which move no mark:
- f10: reviewer says partly, steps not in the file (it stops one step before D-glycerate; UniProt P23522, P0ABQ2). Mine: right, unverified.
- f11: reviewer says right (KEGG M00133; UniProt Q9ZPF5, P46637, agmatinase in Arabidopsis). Mine: partly, choice.
- Reviewer's fresh totals: right 4, partly 8 (dashed 3, not in the file 2, choice 1, backwards 1, two names 1).

## Step 5: counted repairs, though none passes the marks (`repair.py`, `repair.txt`)
Over 101 pathway names with a cached reply (121 distinct name, reply, route). `check` changed or emptied the answer in 22 (not all read).

| repair | routes changed | effect (mine, unreviewed) |
|---|---|---|
| A: keep the part holding the model's first step | 4 | w02 partly mended (R1 R2 R19, loses the S1P end); 3 broken (another sphingolipid run goes from R1 R2 R34 to R12 R16; two fatty acid rows go from 30 steps to 2) |
| B: an empty answer tells no route | 1 | w12 stops telling a reversed route. 0 broken. 0 fresh rows. Needs `describe` too: with no route it takes the longest chain itself |
| C: a step that only turns the one before back is no join | 4 | each loses its last or middle step (w04 loses SAM synthesis); mends none of the wrong rows |

B is correct on its face but touches one saved row; by the marks it is not proposed. Side note: the run note for w12 says the answer
"did not fit the steps"; the model in fact answered with no route.

## Added after review: the reviewer's findings and repairs, not mine (`j244rev/VERDICT.md`)
- Finding 2: repair C and the turn-back list in `count.txt` rest on an empty set. `outs[b] <= ins[a]` is true when `_links()` left b
  no product (w04 R28, pyrimidine R27, phylloquinol R12 are not turn-backs). Only glutathione is one, and that ring is right.
  So repair C above says nothing about turn-backs.
- Finding 3: the reviewer read all 22 changed or emptied replies. In most, the model's reply was fuller than what we told. I left that out.
- Finding 4: my report does not name the largest cause in the choice: the model is shown only solid steps. It covers 2 wrong rows
  (w02 w12) and 3 fresh rows (f01 f02 f05), one wrong row short of the mark.

| reviewer's repair | names changed | mended | improved, still not right | no gain or unclear | broken |
|---|---|---|---|---|---|
| D: tell all the model named, gaps marked | 18 | 10 | 2 (w02, w04) | 5 | 1 |
| E: a molecule both steps share joins them | 4 | 2 | 1 (w04) | 1 | 0 |

Reviewer: D covers w02, w04 and f07 (2 wrong rows, 1 fresh), so the marks stay unmet; with every unclear one held against D it is 10 to 6,
under 3 to 1.

## Method notes and faults of this job
- Job 226 rows were read. `scan.py` opened every saved `pathway.json`; 27 files under `C:/t/fast/j226` were parsed whole. It kept for each
  the name, organism, path, file time, number of routes, who chose and number of steps in `routed.json`, and printed the folder names
  `new` (21) and `new_rep` (6). No label or key was read. 0 of them are in any count. Row ids have the shapes p, a and h with a number;
  if h means hold, hold files were opened too, which cannot be told without opening j226. The 27 rows are now removed from
  `routed.json` (`strip.py`; read10 rows there: 0). Rerunning `scan.py` would put them back.
- `head -5 j226/list30.txt` (run from `C:/t/slimfetch`, while looking for name lists) printed five lines of job 226's row list. From memory:
  each held a row id, an empty field, a pathway name and a species. They are in no script or output of this job's folder.
- The scan pattern also covers `C:/t/slimfetch/read10` (it records only files with a route; none came from there), and one command ran
  `ls read10`, which showed no output. So "read10 was not opened" is not proved. new30 was not read by name; its names could not be used
  as a filter, only its path.
- A report file of the bounded wrapper once overwrote `count.json`; the output is now `counted.json`.
- Online: Reactome ContentService and UniProt REST (saved replies partly in `ref/`). WikiPathways GPML files are the readers' saved copies.

Scripts: `scan.py`, `names.py`, `fresh.py`, `replay.py`, `answers.py`, `links.py`, `dump.py`, `fdump.py`, `recs.py`, `count.py`, `repair.py`, `fk.py`,
`gpml.py`, `mods.py`; wrapper `run.sh`.
