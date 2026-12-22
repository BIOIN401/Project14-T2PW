# Job 68: solid KEGG steps written backwards

Branch slim/fetch-j68, one commit b4838af7 on ef789907. Not merged or pushed. No live run.
t2pw_slim +40 -12 (build/orient.py, 176 lines), tests +17 -4 (test_orient.py). tests/unit: 359 passed, 0 survivors.

## Measure (code ef789907, runs C:/t/fast/ck66, 23 tuning and 32 scored rows, no hold row)
818 distinct solid steps that rest on KEGG database evidence alone (row, reaction, direction). Labels are mine, from the
enzyme and the pathway, not looked up (labels.py, list.py prints every step with its voices). 38 backwards, 31 cannot say
(reversible in the cell or run both ways), 749 right way. ck66 row 12 has no map (made before job 67): add R04173.
Backwards, by row: pb18 14 (fatty acid elongation written as breakdown), pb5 6, pb6 4, pb15 3, pb7 2, pb9 2,
folate 2, one each pb4, pb23, b6, galactose, pantothenate.

## Sources: a turn on that source alone, over all 818 (eval.py, variants.py)
| source | turns right | turns wrong | cannot say |
| KEGG modules of the reaction, all of them opposite | 23 | 2 | 2 |
| modules of the step's own map only (built) | 23 | 1 | 3 |
| irreversible KGML arrow (orient uses it already; what is left) | 1 | 1 | 1 |
| reversible KGML reaction, drawn direction | 3 | 13 | 1 |
| any KGML drawing | 4 | 14 | 2 |
| route: fits turned and not as written | 19 | 77 | 2 |
| KEGG written order (turn back) | 1 | 55 | 1 |
| PathBank gold (never a source) | 8 | 28 | 7 |
Name kind: not a direction source alone; used as a module filter it gives 23/1/2 but loses pantothenate R00977 (a
degradation module inside a biosynthesis map). Reactome: no backwards step has Reactome evidence. Rhea: the code reads
undirected master records only, so it has no voice.

## Rule built
In orient._verdict: when no irreversible arrow speaks, every module of the step's map(s) that lists the reaction votes,
and the step is turned only if all say opposite. Order unchanged: paper wins, route (_keep), chemistry guard.

## Replay (replay.py: old orient against new, then hold, rejoin and summaries, place; replay.out)
| set | found | extra | found with dashed |
| pb36 tuning 23 | +3 | -4 | +2 |
| scored 32 | -1 | 0 | -1 |
| pb12 reframed (frame.out, not in the lines above) | +1 (20 -> 21) | -1 (9 -> 8) | |
Changed rows: pb4 15->16/15->13, pb5 61->60/34->35, pb6 44->45/12->11, pb9 33->35/8->6, folate 8->7/30->30.
Solid steps turned (24), read by hand:
- right (23 by biology, 20 of them on my labelled backwards list): pb5 R04209; pb6 R01870; pb9 R02085, R02765; pb18 14
  elongation steps; b6 R05085; pantothenate R00977/8; pb4 R01056 and R13199, folate R00945 (these three I had "cannot say").
- against me: folate R00943 (now 10-formyl-THF -> formate). The enzyme runs both ways by compartment; PathBank writes the
  old way (the one found step lost on the scored set). Count it as wrong or cannot say.
- pb12 R04173 (job 67's one wrong step) is now right.
- pb5 loses 1 found: PathBank writes R04209 as a decarboxylation, biosynthesis carboxylates (AIR -> CAIR).
- pb4 also loses one duplicate step (rejoin joins it).
Dashed steps turned (11): pb1, pb2 R02569; pb21 R00772, R00959, R01473, R02060; cysteine R01773; histamine R01071,
R03243; pantothenate R02472; taurine R00315. None read as wrong; R02060 and R00315 cannot say.

## Job 67 part C (96a4e9c3, not committed; frame.out)
pb3: found 6 -> 9, extra 5 -> 15 (old orient 16; between check lost: 9 and 15). Its backwards steps R00405, R00727,
R01082, R02569, R02570 are now the right way; I read none of its added solid steps as backwards (R00431, R00726 are
PEP carboxykinase, oxaloacetate -> PEP, right). It passes now. The 4 plant names it reaches stay dashed.

## Not fixed (18 of the 38, and R00943 is new doubt)
- Chemistry guard blocks the right turn (water from EC 3 is the true product of a ring closure): pb5 R01127, pb6 R01993.
- No voice: PRPP made from pyrophosphate (pb5 R01229, R04378); ribonucleotide reductase written to consume thioredoxin
  disulfide (pb5, pb6, 4 steps); folate R00177, R02235; pb4 R02750; pb7 R04880; pb23 R07163 (arrow, route keeps).
  A rule for the first two would put compound ids in the code. Not built.
- Search-loop and module steps are turned only when a stated step asks: pb7 R00734, galactose R00291, pb15 3 steps.
- Unit tests and replays only. Limits: replays start from finished runs; lookups and SBML were not rerun.

## Live rows to run (before: C:/t/fast/ck66)
pb36 rows 4, 5, 6, 9, 12, 18; set32 s_folate, s_b6, s_pantothenate. Each map now costs one link/module call and one get
per module (cached).

## Scripts (C:/t/slimfetch/j68/), run with `bash run.sh <label> <script> [args]`
common.py, gather.py (steps.json), list.py <from> <to>, labels.py, eval.py, variants.py, which.py, replay.py [frame],
lost.py, unit.sh.

## ERRORS.md row A49 (text only, not committed)
| A49 | Solid KEGG steps written backwards | Jobs 65, 67; job 68 on ef789907: 38 of 818 distinct solid database steps | a map step keeps KEGG's written order; orient turns only on an irreversible KGML arrow, and many maps call the reaction reversible (fatty acid elongation 14) | job 68: where no irreversible arrow speaks, all modules of the step's map saying opposite turns it (23 right, 1 doubtful; found +3 pb, -1 scored); left: thioredoxin and PRPP steps, chemistry guard on two ring closures | part |
