# Job 433 RESULT: two location rules, scored against today (no merge)

## Answer
B passes all six marks in all four runs. A passes marks 1 to 5 in all four runs and fails mark 6 in all four (share of link molecules with a place).
The counts support B.

SBML pieces with crossings counted as breaks (sum over rows; today / A / B):
- b1 (29 rows): 95 / 51 / 59, crossings in B: 4
- b2 (29 rows): 88 / 44 / 54, crossings in B: 3
- w1 (30 rows): 90 / 54 / 62, crossings in B: 1 (clean 23: 54/37/38, crossings 0; repeat 7: 36/17/24, crossings 1)
- w2 (30 rows): 92 / 53 / 62, crossings in B: 2 (clean 23: 56/36/39, crossings 1; repeat 7: 36/17/23, crossings 1)
Share of link molecules (solid core step, link molecule) written in a real place, today / A / B:
b1 .639 / .105 / .719; b2 .650 / .090 / .727; w1 .526 / .033 / .590; w2 .580 / .033 / .649.
A loses 415, 436, 301, 332 (step, molecule) pairs of place (b1, b2, w1, w2): only about 10 percent of steps (b1 34 of 337) have a place from the paper or a Reactome record, the rest come from UniProt, GO or neighbours. B gives a place to 62, 60, 39, 42 pairs (in 50, 49, 34, 34 steps); each has a source step with that molecule in that place (62 of 62, 59 of 60, 39 of 39, 42 of 42).
Solid steps lost or gained (by step id and by SBML reaction id): 0 / 0 for A and B in every run. Invalid SBML: 0 rows in every version and run. Page "all joined" but SBML split: 0 rows in today, A, B in every run (slim/loop code: 14, 16, 6, 7 rows, same as job 432). SBML vs drawing disagree: 0 rows in every version and run (after the comparison was limited to link molecules of core steps, see Dead ends). Solid core steps with a place: unchanged by both rules (step keeps its place).
B cost: a molecule of a step with no place is written in the one place other steps have it, a step-level guess the paper does not state (example: a step whose own place is not stated, its substrate written in the mitochondrion because two UniProt-placed steps have it there). A cost: molecule places from UniProt, GO and neighbours are gone (drawing: one "location not stated" region, enzymes labelled with their place).

Breaks left (job 432 causes, sum over rows; A and B columns in tables.md): B leaves crossing 4/3/1/2, membrane 1/3/7/7, two real places 5/5/4/2, no place 7/6/2/4 (b1/b2/w1/w2), dashed step 9/7/15/14, dashed transport 3/1/0/0, other 1/0/3/2, no_step 0/0/0/1. A leaves no place 10/7/4/5, two_places 0/0/2/1, dashed steps unchanged; membrane 0 (nothing is written in a membrane separately), at the cost above.

## Proofs
- today (shared branch code) vs slim/loop code rewrite: pathway.sbml byte-identical in 120 of 120 rows (rows 401 of b1 and b2 have a pathway.json and no saved SBML; both rewrites write one, identical). The slim/loop rewrite matches the saved pathway.sbml of the run in 118 of 118 rows that have one. Drawings of the three drawing rows: pathway.svg of today equals slim/loop's byte for byte.
- draw() and write_description() make no network request: grep of out/*.py and vendor/diagram for urllib, requests, httpx, socket, fetcher finds none (only out/received.py, not called). second_look.gaps, db_place.place_names and compounds.same_molecule read data already in the Pathway.
- Row 401 (b1, b2): saved run has no SBML: listed, not counted.
- File vs module: SBML file pieces equal the module's pieces and every step's link molecules sit in the expected species and compartment, in all rows of all versions (file_eq_module, tables.md).
- Page pieces = counted pieces in all rows that have a solid step; rows with no solid step (w1 542) have a page from dashed steps, not counted.

## Drawings (C:/t/slimfetch/j433/drawings/, png and svg, _loop = slim/loop, _today, _A, _B)
- w1 534 (two real places, no transport): today and B identical (B cannot join two real places: 2 pieces both); A: one region, "all in location not stated unless labelled", one connected flow, enzymes labelled ER membrane and Mitochondrion, 1 piece.
- w1 531 (no place): today two copies of 2,7,4'-trihydroxyisoflavanone and 2-hydroxy-2,3-dihydrogenistein, one in ER and one in not stated; B draws them once in the ER, pieces 3 to 1; A all molecules in not stated, 1 piece.
- b1 403 (old set): SBML pieces today 6, A 4, B 2 (pairs placed 83 / 37 / 92 of 113). Overview and pictures saved; I did not view this one.

## Code
shared branch slim/fetch-j433 (2 commits from 0b782392): t2pw_slim +119 -49, tests +46 -0. out/where.py (83 lines) holds PART_OF, NOWHERE, shown, Where (rule hook, home, cell, of, pieces with cut for crossings); sbml.py, drawing.py, describe.py use it; render.py 15 lines changed (participant's own biological_state_key, falls back to the step's), vendor note added. describe.py 392 lines.
slim/fetch-j433a: +5 -2, tests +19 -0. slim/fetch-j433b: +17 -2, tests +26 -4.
Unit tests: shared 816 passed, A 818 passed, B 819 passed; 0 surviving processes each.

## Dead ends and fixes found on the way
- Rule A first broke SBML writing (KeyError not_stated): compartments were only made for step places. Fixed in the shared branch (used_places includes molecule places, no change for today).
- Scorer: the drawing comparison first flagged 16 rows in today. Cause: the renderer also draws dashed steps, enzymes and regulators, whose molecules sit elsewhere. Limited to the link molecules of core steps, with enzymes, regulators and transports removed from the copy of the model. Then 0 disagreements.
- The shared commit's drawing applies the fold of a part into its organelle (PART_OF) to molecules, as the SBML does. The three drawing rows are byte-identical to slim/loop, so no visible change there; other rows with a part and its organelle may draw differently. Not counted here.
- Crossing cut choice: a step with no place that reaches two real places keeps the larger group (tie: first place key); the other links are the crossings. Another choice would give other counts.

## Scripts (C:/t/slimfetch/j433/)
rewrite433.py, rw.sh, score433.py (uses count432.py copy), sc.sh, summ433.py (tables.md), detail433.py, unit.sh; per-row csv data in score_<version>_<run>.json. out/<version>/<run>/<row>/ holds the rewritten outputs.

## Not done
No hand check of B's pointed molecules for biology beyond five examples. No ERRORS.md row, no merge. The hover note for pointed molecules in the drawing was not built.

# Tables (from summ433.py)
### gemma@b1 old (29 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 95 | 51 | 59 |
| SBML pieces, plain (file) | 95 | 51 | 55 |
| crossings alone | 0 | 0 | 4 |
| link molecules with a place | 497/778 = 0.639 | 82/778 = 0.105 | 559/778 = 0.719 |
| solid core steps with a place | 215/337 = 0.638 | 215/337 = 0.638 | 215/337 = 0.638 |
| solid steps with a placed molecule | 215/337 | 34/337 | 265/337 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 29/29 | 29/29 | 29/29 |
| rows: file = module | 29/29 | 29/29 | 29/29 |
| (slim/loop page: joined, SBML split) | 14 ['403', '411', '502', '505', '506', '507', '508', '509', '511', '514', '519', '522', '523', '524'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.533); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@b2 old (29 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 88 | 44 | 54 |
| SBML pieces, plain (file) | 88 | 44 | 51 |
| crossings alone | 0 | 0 | 3 |
| link molecules with a place | 506/779 = 0.650 | 70/779 = 0.090 | 566/779 = 0.727 |
| solid core steps with a place | 220/340 = 0.647 | 220/340 = 0.647 | 220/340 = 0.647 |
| solid steps with a placed molecule | 220/340 | 30/340 | 269/340 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 29/29 | 29/29 | 29/29 |
| rows: file = module | 29/29 | 29/29 | 29/29 |
| (slim/loop page: joined, SBML split) | 16 ['403', '411', '502', '503', '504', '505', '506', '507', '508', '509', '511', '514', '519', '522', '523', '524'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.560); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w1 all30 (30 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 90 | 54 | 62 |
| SBML pieces, plain (file) | 90 | 54 | 61 |
| crossings alone | 0 | 0 | 1 |
| link molecules with a place | 321/610 = 0.526 | 20/610 = 0.033 | 360/610 = 0.590 |
| solid core steps with a place | 145/272 = 0.533 | 145/272 = 0.533 | 145/272 = 0.533 |
| solid steps with a placed molecule | 145/272 | 8/272 | 179/272 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 30/30 | 30/30 | 30/30 |
| rows: file = module | 30/30 | 30/30 | 30/30 |
| (slim/loop page: joined, SBML split) | 6 ['531', '534', '536', '537', '545', '554'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.493); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w1 clean23 (23 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 54 | 37 | 38 |
| SBML pieces, plain (file) | 54 | 37 | 38 |
| crossings alone | 0 | 0 | 0 |
| link molecules with a place | 228/456 = 0.500 | 10/456 = 0.022 | 251/456 = 0.550 |
| solid core steps with a place | 102/203 = 0.502 | 102/203 = 0.502 | 102/203 = 0.502 |
| solid steps with a placed molecule | 102/203 | 4/203 | 122/203 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 23/23 | 23/23 | 23/23 |
| rows: file = module | 23/23 | 23/23 | 23/23 |
| (slim/loop page: joined, SBML split) | 4 ['531', '534', '536', '545'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.478); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w1 repeat7 (7 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 36 | 17 | 24 |
| SBML pieces, plain (file) | 36 | 17 | 23 |
| crossings alone | 0 | 0 | 1 |
| link molecules with a place | 93/154 = 0.604 | 10/154 = 0.065 | 109/154 = 0.708 |
| solid core steps with a place | 43/69 = 0.623 | 43/69 = 0.623 | 43/69 = 0.623 |
| solid steps with a placed molecule | 43/69 | 4/69 | 57/69 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 7/7 | 7/7 | 7/7 |
| rows: file = module | 7/7 | 7/7 | 7/7 |
| (slim/loop page: joined, SBML split) | 2 ['537', '554'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.539); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w2 all30 (30 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 92 | 53 | 62 |
| SBML pieces, plain (file) | 92 | 53 | 60 |
| crossings alone | 0 | 0 | 2 |
| link molecules with a place | 352/607 = 0.580 | 20/607 = 0.033 | 394/607 = 0.649 |
| solid core steps with a place | 157/270 = 0.581 | 157/270 = 0.581 | 157/270 = 0.581 |
| solid steps with a placed molecule | 157/270 | 8/270 | 191/270 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 30/30 | 30/30 | 30/30 |
| rows: file = module | 30/30 | 30/30 | 30/30 |
| (slim/loop page: joined, SBML split) | 7 ['529', '531', '534', '536', '537', '545', '551'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.547); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w2 clean23 (23 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 56 | 36 | 39 |
| SBML pieces, plain (file) | 56 | 36 | 38 |
| crossings alone | 0 | 0 | 1 |
| link molecules with a place | 262/460 = 0.570 | 10/460 = 0.022 | 286/460 = 0.622 |
| solid core steps with a place | 117/206 = 0.568 | 117/206 = 0.568 | 117/206 = 0.568 |
| solid steps with a placed molecule | 117/206 | 4/206 | 135/206 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 23/23 | 23/23 | 23/23 |
| rows: file = module | 23/23 | 23/23 | 23/23 |
| (slim/loop page: joined, SBML split) | 5 ['531', '534', '536', '545', '551'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.548); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w2 repeat7 (7 rows)

| measure | today | A | B |
|---|---|---|---|
| SBML pieces with crossings as breaks | 36 | 17 | 23 |
| SBML pieces, plain (file) | 36 | 17 | 22 |
| crossings alone | 0 | 0 | 1 |
| link molecules with a place | 90/147 = 0.612 | 10/147 = 0.068 | 108/147 = 0.735 |
| solid core steps with a place | 40/64 = 0.625 | 40/64 = 0.625 | 40/64 = 0.625 |
| solid steps with a placed molecule | 40/64 | 4/64 | 56/64 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 7/7 | 7/7 | 7/7 |
| rows: file = module | 7/7 | 7/7 | 7/7 |
| (slim/loop page: joined, SBML split) | 2 ['529', '537'] | | |

Marks: A: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)FAIL (place share -0.544); B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### Breaks left by cause (sum over rows)

| run group | version | crossing | dashed_transport | membrane | no_place | two_places | dashed_step | two_names | other | no_step |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma@b1 old | today | 0 | 3 | 2 | 46 | 5 | 9 | 0 | 1 | 0 |
| gemma@b1 old | A | 0 | 2 | 0 | 10 | 0 | 9 | 0 | 1 | 0 |
| gemma@b1 old | B | 4 | 3 | 1 | 7 | 5 | 9 | 0 | 1 | 0 |
| gemma@b2 old | today | 0 | 2 | 3 | 42 | 5 | 7 | 0 | 0 | 0 |
| gemma@b2 old | A | 0 | 1 | 0 | 7 | 0 | 7 | 0 | 0 | 0 |
| gemma@b2 old | B | 3 | 1 | 3 | 6 | 5 | 7 | 0 | 0 | 0 |
| gemma@w1 all30 | today | 0 | 0 | 7 | 31 | 4 | 15 | 0 | 3 | 0 |
| gemma@w1 all30 | A | 0 | 0 | 0 | 4 | 2 | 15 | 0 | 3 | 0 |
| gemma@w1 all30 | B | 1 | 0 | 7 | 2 | 4 | 15 | 0 | 3 | 0 |
| gemma@w1 clean23 | today | 0 | 0 | 4 | 16 | 1 | 8 | 0 | 2 | 0 |
| gemma@w1 clean23 | A | 0 | 0 | 0 | 4 | 0 | 8 | 0 | 2 | 0 |
| gemma@w1 clean23 | B | 0 | 0 | 4 | 0 | 1 | 8 | 0 | 2 | 0 |
| gemma@w1 repeat7 | today | 0 | 0 | 3 | 15 | 3 | 7 | 0 | 1 | 0 |
| gemma@w1 repeat7 | A | 0 | 0 | 0 | 0 | 2 | 7 | 0 | 1 | 0 |
| gemma@w1 repeat7 | B | 1 | 0 | 3 | 2 | 3 | 7 | 0 | 1 | 0 |
| gemma@w2 all30 | today | 0 | 0 | 7 | 36 | 2 | 14 | 0 | 2 | 1 |
| gemma@w2 all30 | A | 0 | 0 | 0 | 5 | 1 | 14 | 0 | 2 | 1 |
| gemma@w2 all30 | B | 2 | 0 | 7 | 4 | 2 | 14 | 0 | 2 | 1 |
| gemma@w2 clean23 | today | 0 | 0 | 4 | 18 | 1 | 7 | 0 | 2 | 1 |
| gemma@w2 clean23 | A | 0 | 0 | 0 | 3 | 0 | 7 | 0 | 2 | 1 |
| gemma@w2 clean23 | B | 1 | 0 | 4 | 0 | 1 | 7 | 0 | 2 | 1 |
| gemma@w2 repeat7 | today | 0 | 0 | 3 | 18 | 1 | 7 | 0 | 0 | 0 |
| gemma@w2 repeat7 | A | 0 | 0 | 0 | 2 | 1 | 7 | 0 | 0 | 0 |
| gemma@w2 repeat7 | B | 1 | 0 | 3 | 4 | 1 | 7 | 0 | 0 | 0 |
## Review (fresh Opus slim-reviewer, C:/t/slimfetch/j433rev/VERDICT.md)
- Shared commit: APPROVE. A: correct, but the counts do not support it (fails mark 6 by 0.48 to 0.56). B: APPROVE WITH CONDITIONS; no finding changes a pass mark.
- Reviewer's own recount from the written SBML: matches the per-row files in 354 of 354 rows; SBML against drawing 0 of 1220 steps differ in today, A and B.
- Condition on B: B does not read the step's own enzyme records. It points a link molecule into a place the step's record names otherwise in
  about 9, 11, 5 and 5 pairs (b1, b2, w1, w2). Of five pointers the reviewer checked, 3 contradict a record and 2 agree. Undoing only those
  pointers: b1 509 4 to 5 pieces, b2 412 3 to 4, b1 502 1 to 3, w1 527 7 to 10. Suggested fix in where.py: do not point when the step's records
  name places and none is the pointed place or its organelle. Not built or measured in full here.
- Drawing in the shared commit: 6 of 120 drawings change (b1 504, b2 504, w1 526, w1 535, w2 526, w2 535). With the new per-molecule place key
  removed, the drawing model equals slim/loop's in all 120 rows, so each change is the fold of a membrane part into its organelle and nothing
  else. It fixes a mismatch slim/loop had (504 r7: plastid in the SBML, chloroplast_stroma in the drawing). It breaks the brief's "today
  unchanged" for the drawing only.
- A does not reach dashed steps in the drawing (their molecules keep the step's place): 316 placements.
- Crossing tie rule: ties to the last key instead of the first gives b1 58 and b2 53 instead of 59 and 54. No mark changes.

# Part 2: B2 (commit ac0dcbcb on slim/fetch-j433b), the reviewer's condition
Cause (reviewer, finding 1): where.py rule() pointed from other steps only and never read the step's own recorded_places.
Fix: in rule(), a molecule of an unplaced step is not pointed when the step's recorded_places name known places (keys in places.KNOWN via
db_place._key) and none is the pointed place, a part of it or the organelle around it (INSIDE). No record: as before. +9 -2 in t2pw_slim, +14 -0 test
(test_rule_b_does_not_point_against_the_steps_own_record: named place pointed, other place not pointed, organelle around pointed). Unit tests: 820 passed, 0 survivors.
Scoring: rewrite B2 (rw.sh), then score B2, B (checkout ce496235) and today (8d0e9bc1) back to back with the same score433.py, each under its own code. score433 gained
two fields (pointed, contradict; the check is written again in the scorer). Tables: tables2.md (summ2.py). Six marks pass for B2 in all seven groups; contradicting pointers B -> B2: 13->0, 21->0, 11->0, 9->0 (b1,b2,w1,w2).
B2 undoes some of B's joins (pieces back up) in b1 rows 412, 502 (2), 509, 519; b2 412, 502 (3), 509, 519; w1 527 (3), 530; w2 527 (3), 554. Its cost: link molecule place share 0.719 -> 0.707, 0.727 -> 0.712, 0.590 -> 0.580, 0.649 -> 0.641 (still above today).
### gemma@b1 old (29 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 95 | 59 | 64 |
| SBML pieces, plain (file) | 95 | 55 | 60 |
| pointed molecules | 0 | 139 | 126 |
| pointed against the step record | 0 | 13 | 0 |
| crossings alone | 0 | 4 | 4 |
| link molecules with a place | 497/778 = 0.639 | 559/778 = 0.719 | 550/778 = 0.707 |
| solid core steps with a place | 215/337 = 0.638 | 215/337 = 0.638 | 215/337 = 0.638 |
| solid steps with a placed molecule | 215/337 | 265/337 | 258/337 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 29/29 | 29/29 | 29/29 |
| rows: file = module | 29/29 | 29/29 | 29/29 |
| (slim/loop page: joined, SBML split) | 14 ['403', '411', '502', '505', '506', '507', '508', '509', '511', '514', '519', '522', '523', '524'] | | |
| B joins (pieces under today) / B2 undoes | 36 / 5 rows {'412': 1, '502': 2, '509': 1, '519': 1} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@b2 old (29 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 88 | 54 | 60 |
| SBML pieces, plain (file) | 88 | 51 | 58 |
| pointed molecules | 0 | 136 | 115 |
| pointed against the step record | 0 | 21 | 0 |
| crossings alone | 0 | 3 | 2 |
| link molecules with a place | 506/779 = 0.650 | 566/779 = 0.727 | 555/779 = 0.712 |
| solid core steps with a place | 220/340 = 0.647 | 220/340 = 0.647 | 220/340 = 0.647 |
| solid steps with a placed molecule | 220/340 | 269/340 | 261/340 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 29/29 | 29/29 | 29/29 |
| rows: file = module | 29/29 | 29/29 | 29/29 |
| (slim/loop page: joined, SBML split) | 16 ['403', '411', '502', '503', '504', '505', '506', '507', '508', '509', '511', '514', '519', '522', '523', '524'] | | |
| B joins (pieces under today) / B2 undoes | 34 / 6 rows {'412': 1, '502': 3, '509': 1, '519': 1} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w1 all30 (30 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 90 | 62 | 66 |
| SBML pieces, plain (file) | 90 | 61 | 66 |
| pointed molecules | 0 | 168 | 157 |
| pointed against the step record | 0 | 11 | 0 |
| crossings alone | 0 | 1 | 0 |
| link molecules with a place | 321/610 = 0.526 | 360/610 = 0.590 | 354/610 = 0.580 |
| solid core steps with a place | 145/272 = 0.533 | 145/272 = 0.533 | 145/272 = 0.533 |
| solid steps with a placed molecule | 145/272 | 179/272 | 174/272 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 30/30 | 30/30 | 30/30 |
| rows: file = module | 30/30 | 30/30 | 30/30 |
| (slim/loop page: joined, SBML split) | 6 ['531', '534', '536', '537', '545', '554'] | | |
| B joins (pieces under today) / B2 undoes | 28 / 4 rows {'527': 3, '530': 1} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w1 clean23 (23 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 54 | 38 | 39 |
| SBML pieces, plain (file) | 54 | 38 | 39 |
| pointed molecules | 0 | 101 | 95 |
| pointed against the step record | 0 | 6 | 0 |
| crossings alone | 0 | 0 | 0 |
| link molecules with a place | 228/456 = 0.500 | 251/456 = 0.550 | 249/456 = 0.546 |
| solid core steps with a place | 102/203 = 0.502 | 102/203 = 0.502 | 102/203 = 0.502 |
| solid steps with a placed molecule | 102/203 | 122/203 | 120/203 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 23/23 | 23/23 | 23/23 |
| rows: file = module | 23/23 | 23/23 | 23/23 |
| (slim/loop page: joined, SBML split) | 4 ['531', '534', '536', '545'] | | |
| B joins (pieces under today) / B2 undoes | 16 / 1 rows {'530': 1} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w1 repeat7 (7 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 36 | 24 | 27 |
| SBML pieces, plain (file) | 36 | 23 | 27 |
| pointed molecules | 0 | 67 | 62 |
| pointed against the step record | 0 | 5 | 0 |
| crossings alone | 0 | 1 | 0 |
| link molecules with a place | 93/154 = 0.604 | 109/154 = 0.708 | 105/154 = 0.682 |
| solid core steps with a place | 43/69 = 0.623 | 43/69 = 0.623 | 43/69 = 0.623 |
| solid steps with a placed molecule | 43/69 | 57/69 | 54/69 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 7/7 | 7/7 | 7/7 |
| rows: file = module | 7/7 | 7/7 | 7/7 |
| (slim/loop page: joined, SBML split) | 2 ['537', '554'] | | |
| B joins (pieces under today) / B2 undoes | 12 / 3 rows {'527': 3} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w2 all30 (30 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 92 | 62 | 66 |
| SBML pieces, plain (file) | 92 | 60 | 65 |
| pointed molecules | 0 | 140 | 131 |
| pointed against the step record | 0 | 9 | 0 |
| crossings alone | 0 | 2 | 1 |
| link molecules with a place | 352/607 = 0.580 | 394/607 = 0.649 | 389/607 = 0.641 |
| solid core steps with a place | 157/270 = 0.581 | 157/270 = 0.581 | 157/270 = 0.581 |
| solid steps with a placed molecule | 157/270 | 191/270 | 187/270 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 30/30 | 30/30 | 30/30 |
| rows: file = module | 30/30 | 30/30 | 30/30 |
| (slim/loop page: joined, SBML split) | 7 ['529', '531', '534', '536', '537', '545', '551'] | | |
| B joins (pieces under today) / B2 undoes | 30 / 4 rows {'527': 3, '554': 1} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w2 clean23 (23 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 56 | 39 | 39 |
| SBML pieces, plain (file) | 56 | 38 | 38 |
| pointed molecules | 0 | 81 | 78 |
| pointed against the step record | 0 | 3 | 0 |
| crossings alone | 0 | 1 | 1 |
| link molecules with a place | 262/460 = 0.570 | 286/460 = 0.622 | 286/460 = 0.622 |
| solid core steps with a place | 117/206 = 0.568 | 117/206 = 0.568 | 117/206 = 0.568 |
| solid steps with a placed molecule | 117/206 | 135/206 | 135/206 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 23/23 | 23/23 | 23/23 |
| rows: file = module | 23/23 | 23/23 | 23/23 |
| (slim/loop page: joined, SBML split) | 5 ['531', '534', '536', '545', '551'] | | |
| B joins (pieces under today) / B2 undoes | 17 / 0 rows {} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### gemma@w2 repeat7 (7 rows)

| measure | today | B | B2 |
|---|---|---|---|
| SBML pieces with crossings as breaks | 36 | 23 | 27 |
| SBML pieces, plain (file) | 36 | 22 | 27 |
| pointed molecules | 0 | 59 | 53 |
| pointed against the step record | 0 | 6 | 0 |
| crossings alone | 0 | 1 | 0 |
| link molecules with a place | 90/147 = 0.612 | 108/147 = 0.735 | 103/147 = 0.701 |
| solid core steps with a place | 40/64 = 0.625 | 40/64 = 0.625 | 40/64 = 0.625 |
| solid steps with a placed molecule | 40/64 | 56/64 | 52/64 |
| solid steps lost / gained (step id) | 0 / 0 | 0 / 0 | 0 / 0 |
| SBML reactions lost / gained | 0 / 0 | 0 / 0 | 0 / 0 |
| rows: page joined, SBML split | 0 [] | 0 [] | 0 [] |
| rows: SBML and drawing disagree | 0 [] | 0 [] | 0 [] |
| rows: invalid SBML | 0 [] | 0 [] | 0 [] |
| rows: page pieces = counted pieces | 7/7 | 7/7 | 7/7 |
| rows: file = module | 7/7 | 7/7 | 7/7 |
| (slim/loop page: joined, SBML split) | 2 ['529', '537'] | | |
| B joins (pieces under today) / B2 undoes | 13 / 4 rows {'527': 3, '554': 1} | | |

Marks: B: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS; B2: (1)PASS (2)PASS (3)PASS (4)PASS (5)PASS (6)PASS

### Breaks left by cause (sum over rows)

| run group | version | crossing | dashed_transport | membrane | no_place | two_places | dashed_step | two_names | other | no_step |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma@b1 old | today | 0 | 3 | 2 | 46 | 5 | 9 | 0 | 1 | 0 |
| gemma@b1 old | B | 4 | 3 | 1 | 7 | 5 | 9 | 0 | 1 | 0 |
| gemma@b1 old | B2 | 4 | 3 | 1 | 12 | 5 | 9 | 0 | 1 | 0 |
| gemma@b2 old | today | 0 | 2 | 3 | 42 | 5 | 7 | 0 | 0 | 0 |
| gemma@b2 old | B | 3 | 1 | 3 | 6 | 5 | 7 | 0 | 0 | 0 |
| gemma@b2 old | B2 | 2 | 2 | 3 | 12 | 5 | 7 | 0 | 0 | 0 |
| gemma@w1 all30 | today | 0 | 0 | 7 | 31 | 4 | 15 | 0 | 3 | 0 |
| gemma@w1 all30 | B | 1 | 0 | 7 | 2 | 4 | 15 | 0 | 3 | 0 |
| gemma@w1 all30 | B2 | 0 | 0 | 7 | 7 | 4 | 15 | 0 | 3 | 0 |
| gemma@w1 clean23 | today | 0 | 0 | 4 | 16 | 1 | 8 | 0 | 2 | 0 |
| gemma@w1 clean23 | B | 0 | 0 | 4 | 0 | 1 | 8 | 0 | 2 | 0 |
| gemma@w1 clean23 | B2 | 0 | 0 | 4 | 1 | 1 | 8 | 0 | 2 | 0 |
| gemma@w1 repeat7 | today | 0 | 0 | 3 | 15 | 3 | 7 | 0 | 1 | 0 |
| gemma@w1 repeat7 | B | 1 | 0 | 3 | 2 | 3 | 7 | 0 | 1 | 0 |
| gemma@w1 repeat7 | B2 | 0 | 0 | 3 | 6 | 3 | 7 | 0 | 1 | 0 |
| gemma@w2 all30 | today | 0 | 0 | 7 | 36 | 2 | 14 | 0 | 2 | 1 |
| gemma@w2 all30 | B | 2 | 0 | 7 | 4 | 2 | 14 | 0 | 2 | 1 |
| gemma@w2 all30 | B2 | 1 | 0 | 7 | 9 | 2 | 14 | 0 | 2 | 1 |
| gemma@w2 clean23 | today | 0 | 0 | 4 | 18 | 1 | 7 | 0 | 2 | 1 |
| gemma@w2 clean23 | B | 1 | 0 | 4 | 0 | 1 | 7 | 0 | 2 | 1 |
| gemma@w2 clean23 | B2 | 1 | 0 | 4 | 0 | 1 | 7 | 0 | 2 | 1 |
| gemma@w2 repeat7 | today | 0 | 0 | 3 | 18 | 1 | 7 | 0 | 0 | 0 |
| gemma@w2 repeat7 | B | 1 | 0 | 3 | 4 | 1 | 7 | 0 | 0 | 0 |
| gemma@w2 repeat7 | B2 | 0 | 0 | 3 | 9 | 1 | 7 | 0 | 0 | 0 |