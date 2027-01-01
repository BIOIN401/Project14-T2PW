# Job 432: connectivity with place, count only

## Answer
Most breaks are about place, in all four runs. Place breaks (sbml - mol) against molecule breaks (mol - 1), share of all breaks that are place:
- gemma@b1 (29 rows): 56 vs 10, 85%.
- gemma@b2 (29 rows): 52 vs 7, 88%.
- gemma@w1 (30 rows): 42 vs 18, 70% (clean 23: 21 vs 10, 68%; repeat 7: 21 vs 8, 72%).
- gemma@w2 (30 rows): 45 vs 17, 73% (clean 23: 23 vs 10, 70%; repeat 7: 22 vs 7, 76%).
The mark ("most" = more than half) holds in every run and every subgroup. The runs do not disagree. The supported next job is storing the
enzyme's place apart from its molecules' places. Inside place breaks the big cause is "a step with no place": 46 of 56, 42 of 52, 31 of 42,
36 of 45. Membrane beside compartment is small (2, 3, 7, 7), so is two real places (5, 5, 4, 2) and a dashed transport (3, 2, 0, 0).
Molecule breaks are nearly all a dashed step that would join (9 of 10, 7 of 7, 15 of 18, 14 of 17); no step found at all is 0, 0, 0, 1.
Caution from what-if A: an unplaced step taking its neighbours' place joins 21 to 24 pieces, but almost none of those joins are backed by a record
(see what-ifs). So "store the place apart" alone fixes the page/file mismatch only if the place itself has a source; the counts show where
the splits are, not that the place can be found.

## Saved case (page says joined, SBML split)
b1 row 507 (also 509, 514 and 12 more rows in b1): description.md says "Its steps are all joined"; pathway.sbml has 2 pieces (r2 in cytosol;
r3 and r5 with no place; they share molecule c6 but c6_cytosol and c6_not_stated are two species with no transport). Seen in the file by hand, below.
Existing in all four runs: page-joined rows that are split: b1 14 of 22, b2 16 of 24, w1 6 of 18, w2 7 of 18.

## Method
Script `C:/t/slimfetch/j432/count432.py` (288 lines); summary `summ432.py` (`summary.txt`); hand view `hand432.py`. It imports _Route, _Text, _solid,
shown, PART_OF, _sid, NOWHERE from the frozen tree C:/t/frz-7803b/slim (PYTHONPATH), run through bounded_run.py with --cwd C:/t/slimfetch/j432,
0 survivors. Outputs: `gemma@b1.csv` b2, w1, w2 (one row per pathway) and `.json` (disagreements, (h) detail). Runtime 2.3 s for all four.
- Step set: `shown(r)` and `_solid(r)` minus `_Route.idle` (row 542 has none: see below). Link molecules: `_Text.link()`.
- mol = `_Route(t, core).pieces()` called as is.
- sbml: nodes (molecule, home(molecule, step place)). `home()` is a closure in write_sbml, so it is RESTATED in 4 lines (make_home in the script):
  same `at` (all non-dashed shown steps, neighbours too, plus transport ends), same `moved`, same PART_OF rule, unplaced = `not_stated`.
  Solid core transports (status not possible, scope not neighbour) join (cargo, from) to (cargo, to), only for cargo that is a link molecule of some counted step.
- Membrane to beside-space table (literal, place keys seen in the four runs):
  er_membrane: endoplasmic_reticulum, cytosol, cytosolic_face_of_the_er_membrane; cytosolic_face_of_the_er_membrane: cytosol, er_membrane;
  mitochondrial_inner_membrane: mitochondrion, mitochondrial_intermembrane_space; chloroplast_inner_membrane: chloroplast_stroma, plastid, chloroplast_envelope;
  chloroplast_envelope: plastid, chloroplast_stroma, cytosol; plasma_membrane: cytosol, extracellular, cell, intracellular, apoplastic_space, cell_surface;
  inner_membrane: cytosol, periplasm. (My reading of which place key borders which; pairs are unordered.)
- Place break causes: start from the sbml partition and add unions in the order dashed transport (d), membrane pair (b), no place (a), two real places (c);
  each union that lowers the piece count takes its cause. The four add up to sbml - mol (asserted for every row).
- Molecule break causes: start from the mol partition; add dashed shown steps (e), two compounds one name or shared ChEBI/KEGG/InChIKey (f),
  then (h) neighbour steps, idle steps, all participants of any shown step (join only through a carrier, currency or side molecule); the rest is (g).
  Sums equal mol - 1 (asserted).
- SBML check: reads pathway.sbml with libsbml. For each counted step every link molecule must sit in the expected species id and compartment on the right side
  of the reaction; pieces are then counted again from the file's reactants and products (plus transport reactions) and must equal sbml.
  First run showed a bug of mine (row 403 counted 7 from the file): a transport can pass cargo through a place no step uses; fixed, then 0 disagreements.
  Limit: link molecules and the set of counted steps come from my own code, so the file check proves the file matches the count, not that the step set is right.

## Per run totals
Rows: b1/b2 have 29 counted (401 has no pathway.sbml or description.md in either: NO SBML, not counted). w1/w2 have 30.
"agree" = rows where the file check passed and file pieces = sbml.

| run | rows | steps | placed | unplaced | mol | sbml | agree | page joined | joined and split | rows sbml=1 |
|---|---|---|---|---|---|---|---|---|---|---|
| b1 | 29 | 337 | 215 | 122 | 39 | 95 | 29/29 | 22 | 14 | 8 |
| b2 | 29 | 340 | 220 | 120 | 36 | 88 | 29/29 | 24 | 16 | 8 |
| w1 all | 30 | 272 | 145 | 127 | 48 | 90 | 30/30 | 18 | 6 | 13 |
| w1 clean 23 | 23 | 203 | 102 | 101 | 33 | 54 | 23/23 | 15 | 4 | 12 |
| w1 repeat 7 | 7 | 69 | 43 | 26 | 15 | 36 | 7/7 | 3 | 2 | 1 |
| w2 all | 30 | 270 | 157 | 113 | 47 | 92 | 30/30 | 18 | 7 | 12 |
| w2 clean 23 | 23 | 206 | 117 | 89 | 33 | 56 | 23/23 | 15 | 5 | 11 |
| w2 repeat 7 | 7 | 64 | 40 | 24 | 14 | 36 | 7/7 | 3 | 2 | 1 |

Here mol and sbml are sums of per-row piece counts (each row counts at least 1). Rows with mol = 1: b1 22, b2 24, w1 19 (clean 16, rep 3), w2 19 (16, 3).
Page joined and split rows: b1 403 411 502 505 506 507 508 509 511 514 519 522 523 524; b2 the same plus 503 504 minus none (16: adds 503, 504);
w1 531 534 536 537 545 554 (537 and 554 are repeats); w2 529 531 534 536 537 545 551 (529 and 537 are repeats).
Page/mol disagreement: row 542 in w1 and w2 (no solid core step: the page routes over the dashed steps and says 4 separate pieces; the counted
set is empty so mol = 1). Every other row: page "all joined" iff mol = 1.

## Causes (counts of breaks)
| run | place: no place (a) | membrane (b) | two places (c) | dashed transport (d) | mol: dashed step (e) | two names (f) | other (h) | none (g) |
|---|---|---|---|---|---|---|---|---|
| b1 | 46 | 2 | 5 | 3 | 9 | 0 | 1 | 0 |
| b2 | 42 | 3 | 5 | 2 | 7 | 0 | 0 | 0 |
| w1 all | 31 | 7 | 4 | 0 | 15 | 0 | 3 | 0 |
| w1 clean 23 | 16 | 4 | 1 | 0 | 8 | 0 | 2 | 0 |
| w1 repeat 7 | 15 | 3 | 3 | 0 | 7 | 0 | 1 | 0 |
| w2 all | 36 | 7 | 2 | 0 | 14 | 0 | 2 | 1 |
| w2 clean 23 | 18 | 4 | 1 | 0 | 7 | 0 | 2 | 1 |
| w2 repeat 7 | 18 | 3 | 1 | 0 | 7 | 0 | 0 | 0 |

(h) rows, one line each. All are "only a carrier, currency or side molecule joins the two pieces": b1 504, w1 529 (repeat), w1 541, w1 552, w2 541, w2 552.
(g) no step found: w2 row 530 (1). (f) is 0 in all runs: two ids with one name are already merged before the file is written.

## Place breaks by what they are, in words
A step with no place is the main cause. Its share of place breaks per run: b1 82%, b2 81%, w1 74%, w2 80%.

## What-ifs (copies in memory; upper bounds, not results)
Pieces left (sbml before in brackets), joins that only exist through a place no record supports (unsupported), in brackets.
A = an unplaced step takes the place all its placed neighbours agree on, repeated. Supported only if that place is in the step's own recorded_places.
B = a step in a membrane has its molecules in the space beside it (table above; with two spaces the one its neighbours use, else none).
Supported only if recorded_places names that space (place_from holds a database accession, not a space, so it never supports a space).
Unsupported = (pieces with only supported assignments) - (pieces with all assignments).

| run | before | A | B | A+B | A unsupported | B unsupported | A+B unsupported |
|---|---|---|---|---|---|---|---|
| b1 | 95 | 74 | 93 | 72 | 20 | 2 | 22 |
| b2 | 88 | 67 | 85 | 64 | 23 | 3 | 26 |
| w1 all | 90 | 64 | 85 | 59 | 23 | 5 | 28 |
| w1 clean 23 | 54 | 38 | 50 | 34 | 14 | 4 | 18 |
| w1 repeat 7 | 36 | 26 | 35 | 25 | 9 | 1 | 10 |
| w2 all | 92 | 66 | 87 | 61 | 24 | 5 | 29 |
| w2 clean 23 | 56 | 41 | 52 | 37 | 14 | 4 | 18 |
| w2 repeat 7 | 36 | 25 | 35 | 24 | 10 | 1 | 11 |

The floor for any place-only fix is mol (b1 39, b2 36, w1 48, w2 47). A gets about two thirds of the way to that floor (b1: 21 of 56 place breaks) but
20 of those 21 joins rest on no recorded place. B joins 2 to 7 per run. Unplaced steps are the main split, and a place for them is mostly not recorded in the file.

## Hand checks (six rows of b1, from pathway.sbml read by eye with `hand432.py`: output `hand_a.txt`, `hand_b.txt`)
- 408: 7 steps all cytosol, chain c14>c9>c4>c7>c12>c1>c2 with r6 feeding c14: 1 piece. sbml 1, mol 1. Joined, agrees.
- 510: 5 steps all cytosol, chain c1>c3>c6>c15>c11>c12: 1 piece. sbml 1, mol 1. Joined, agrees.
- 507 (sbml > mol): r2 in cytosol (c3 to c6,c7,c8); r3 and r5 not_stated share c1. c6 is in both places, no transport: 2 pieces. mol 1. Cause: no place (1). Agrees.
- 509 (sbml > mol): pieces {r5,r8} plastid, {r64} plastid, {r14,r30} cytosol, {r61} cytosol, {r7,r16} not_stated = 5. mol 1. Causes 1 no place, 3 two places. Agrees.
- 503 (mol break): plastid cluster r3 r20 r33 r45 r46 r47; r38 alone; cytosol r7 r8 r32; r40 not_stated = 4 in the file. mol 3 (r38, cytosol group, rest). 1 place break (no place), 2 molecule breaks (dashed steps). Agrees.
- 412 (mol break): {r1,r5,r6} not_stated, {r2} cytosol, {r3} er_membrane, {r4} er_membrane = 4. mol 2 ({r2,r3} joined by c5, {r1,r4,r5,r6} by c2 and c14). Place breaks: cytosol vs er_membrane (membrane 1), r4 vs r1 (no place 1); mol break 1 dashed. Agrees.
- 514 (joined on the page, split): peroxisome {r4,r10,r11,r24}, cytosol {r8,r9}, cytosol {r13,r14,r15} = 3; two dashed transports would join them. Agrees.
In all seven my by-eye count equals the script (sbml, mol and causes).

## Not done
- No slim-coder agent or fresh slim-reviewer was used (I am a subagent and cannot launch them); the reviewer recount of the six rows is still to do.
- No ROUND entry or commit (the brief says no commit). The script is the only code; nothing in slim/ or the runs was touched.
- Causes use my table of membrane neighbours: a different table moves counts between (b) and (c) only.
- What-if A uses raw neighbour place keys (no PART_OF step when comparing), so it may under-join by a few.
- Transports: only core, non-dashed ones join (neighbour transports in the file are left out, as for steps).

## Caveats (fits only the tested rows)
- Row 542 (no solid core step) is counted as 1 and 1; the page counts 4.
- Unplaced steps with several recorded places (the file keeps them unchosen) count as unplaced; A only accepts a place in that list as supported.

## Main session hand check (six rows of the new set, read from pathway.sbml directly; the coder's six were all b1)
Each read by listing every SBML reaction with its reactant, product and modifier species ids and the compartments, then joining by hand
on the main molecules (water, oxygen, H+, NAD(P)H, the reductase carriers and other cofactors left out).
| run/row | kind | mol | sbml by hand | script | what splits it |
|---|---|---|---|---|---|
| w1 534 | page joined, split | 1 | 2 | 1 / 2 | Calcidiol is c6_er_membrane and c6_mitochondrion, no transport: two real places (c) |
| w1 531 | page joined, split | 1 | 3 | 1 / 3 | two P450 steps in er_membrane, their products go on in not_stated: no place (a), two breaks |
| w1 540 | joined | 1 | 1 | 1 / 1 | all cytosol, one chain |
| w2 553 | joined | 1 | 1 | 1 / 1 | all cytosol, one chain |
| w1 548 | molecule break | 2 | 2 | 2 / 2 | nothing makes 2-phospho-L-lactate; the dashed step r1 (L-lactate to it) would join: dashed step (e) |
| w2 530 | place + molecule | 2 | 3 | 2 / 3 | r12 in cytosol, the rest not stated (a); nothing in the file makes isoliquiritigenin (g) |
All six agree with the script. Note on w1 531: by molecule its two branches are joined only through S-adenosyl-L-methionine and UDP-glucose,
which `_Text.link()` keeps as joins. Both counts use that rule, so the comparison stands, but the page's "joined" there leans on it.
