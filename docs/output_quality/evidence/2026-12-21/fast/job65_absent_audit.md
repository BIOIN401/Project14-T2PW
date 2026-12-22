# Job 65: why gold steps are absent (report only, no code change, nothing committed)

Code wt65 26901be9, runs `C:/t/fast/m58/{pb36,set32}/runs`. 23 pb36 tuning rows and 32 scored rows. Hold rows never loaded.
Per step: `absent_steps.csv` (set, row, gold step, source ids, cause, file:line, detail, other causes that hold, gold index).
"Absent" = not found by `score.py` even with every possible step made solid. pb 179, scored 56, total 235.

## Headline
1. 40 of 235 "absent" steps are in the output, written the other way round: 17 ours wrong (15 of them solid), 16 gold written
   against biology (ours right), 7 reversible either way.
2. 17 wrong-way steps are wrong steps in our output. Job 60's `orient` (slim/fetch-j60, not in this base) recovers 10 on replay.
3. 16 of 55 rows read no KEGG map at all, and reading one by name holds the largest block of real missing steps (rows 12, 15, 3).
4. A general compound identity merge is worth 0 found steps on these rows.
5. Papers are not the lever: a kept paper names both compounds for 7 absent steps, a found and dropped abstract for 15.

## Causes (first cause per step; the CSV lists every one that holds)
| cause | pb | 32 | file:line | general fix and what it brings |
|---|---|---|---|---|
| gold odd (free acid for ACP-bound, tRNA, protein carrier, photo-isomer, one-sided) | 42 | 6 | gold | none; row 18 has 27 |
| no map read, organism has a gene for the reaction | 31 | 13 | kegg.py:138-139 | proposal 2 |
| no source anywhere we look | 26 | 8 | - | none |
| there, written the wrong way (ours wrong) | 16 | 1 | orient.py:96-97, kegg.py:238 | proposal 1 |
| gold written the other way (ours right) | 14 | 2 | gold | none (scorer S3, PO rejected) |
| there under a name or stereo form the scorer misses | 13 | 2 | score.py norm | 8 are pb32 `a ... [acp]`, `3R-` against our `[acyl-carrier protein]`; all dashed |
| on a map that was not read (another map was) | 12 | 3 | kegg.py:139 | none proposed; 6 are pb21 (map00541) |
| MAP_CAP cut a no-gene reaction | 6 | 6 | kegg.py:156 | reject, below |
| no map read, no organism gene | 4 | 3 | kegg.py:139 | none |
| reversible, written the other way | 3 | 4 | score.py | none |
| Reactome has it, pathway not named exactly | 4 | 2 | reactome.py:42 | too few |
| gold lumps two KEGG reactions | 3 | 1 | score.py:330 | none |
| KEGG reaction on no map | 2 | 2 | kegg.py:140 | none |
| split, extractor, other map no gene, PlantCyc name, paper not kept | 3 | 3 | - | none |

## Sources per absent step (all that hold)
| set | n | KEGG reaction | with a gene | two-step only | module | Reactome | PlantCyc | kept paper | dropped abstract | none |
| pb | 179 | 100 | 87 | 4 | 42 | 31 | 0 | 4 | 14 | 69 |
| 32 | 56 | 42 | 29 | 2 | 16 | 6 | 8 | 3 | 1 | 11 |
"Paper" means both main names within 400 characters; it does not mean the step is stated.

## Rows read closely (brief step 4)
- 18 fatty acid (30 absent): 27 are PathBank writing synthase intermediates as free acids (3-oxohexanoic acid and so on) with
  malonic and acetic acid half steps. KEGG works on [acp] and has no such reaction. Nothing general fetches them.
- 2 gluconeogenesis (6): 5 are gold written glycolytic, ours runs gluconeogenic. 1 is malate dehydrogenase on another map.
- 11 methionine (6): 3 odd (tRNA, thioredoxin), 2 on the folate map, 1 gold reversed.
- 12 glycine and serine (15): no map at all (`find/pathway/glycine and serine` has no hit). 11 are no-map.
- 14 bile (5): misc, one each. 16 arachidonic (12): 6 no source (isoprostanes and the like), 3 MAP_CAP, 2 wrong way.
- 15 steroidogenesis (21): 18 no-map. kegg.py:139 took "Ovarian steroidogenesis", a signalling map with no reactions, and stopped.
  Cholesterol does the same with "Cholesterol metabolism".
- 21 amino sugar (6): all sialic acid, on map00541, read map00520 only.
- 23 retinol (11): 4 photo-isomers, 3 no source.
- 3 TCA (5): "Citric acid cycle" never matches "Citrate cycle (TCA cycle)".

## Wrong-way steps (brief: step labels)
Wrong in ours: pb6:4, pb7:3, pb7:24, pb8:11, pb8:21, pb9:3, 13, 17, 21, 30, 34, 38, pb13:20, pb15:38, pb16:17, 40, heme:16
(row:gold index). Labels are my reading of our step, the KGML arrow (`rev.py`) and the enzyme; not looked up elsewhere.
Cause for most: a map step is solid in KEGG's written side order, and `orient._keep` turns a solid step only when a stated
step asks, so an irreversible map arrow alone never turns it (rows with no paper steps: never).

## Glucose 6-phosphate and compound identity (brief step 5)
`idmerge.py`: compounds joined by name without stereo prefix (A), plus shared KEGG names (B). Found +0 pb, +0 on 32.
Extras -1 pb, -2 on 32. It would leave 9 (pb) and 12 (32) solid steps as visible copies of another, which could then be dropped.
Gold steps lost to the glucose 6-phosphate split: 1, dashed not absent (pb4 F6P to G6P, the A42 `off_route` case). The merge
is worth at most that 1 step and about 20 duplicate steps on these rows. It is not the next lever.

## Rejected (replayed on all 53 rows, `sim.py`, `gate.py`)
| change | found (solid) | absent to dashed | added steps |
| drop MAP_CAP | 0 / 0 | pb 5, 32 6 | 203 and 262, all dashed |
| drop the duplicate-product rule (kegg.py:210) | 0 | 0 | 0. I suspected this rule; it drops none of these steps |
| map picked by the pathway's compounds, not own (dashed) | 0 / 0 | pb 34, 32 11 | 312 and 1015 |
| same, taken as own (solid) when the map holds 40% of main compounds | pb +35, 32 +5 | - | extras pb +87, 32 +317 |
The compound share does not separate the right map from a wrong one: wrong generic maps hold 100%.

## Proposals
1. **Merge job 60's orient commit (79d5b373).** Already written; `build/orient.py`. Replay of that file on these runs:
   pb +6 found, -6 extra (18 steps turned); 32 +1 found, -1 extra (5 turned). Lost: pb5 two steps, pb17 one (job 60 reports
   these as right by KGML). Still wrong after it: pb6:4, pb7:3, pb7:24, pb9:3, pb9:38 (reversible arrow or possible step),
   pb13:20 and pb15:38 (no map note).
2. **When the name search finds no map with reactions, choose one.** `lookup/kegg.py:138-139` (skip maps with no reactions)
   and `kegg_solid.own_map`. Two sizes:
   a. Code only: a map title that holds every word of the name, in any order. Reaches one row of 55, pb12: score +8 found,
      extra +4 solid. Read by hand: 9 right and in gold, 3 real not in PathBank (R02565, R03425, R03815), 2 wrong
      (R01025 choline with alanine; R04173 written backwards). No scored row changes.
   b. One model call that picks a title from `list/pathway` or says none, only when (a) and the name fail. Replayed with the
      titles chosen by me, so an upper bound and the call itself is untested: pb3 +3 found, +11 extra (PDH/KGDH half
      reactions, SUCLA, PEPCK: real); pb15 +22 found, +58 extra (estrogen, androgen and neurosteroid reactions, gene backed,
      real human steroid steps PathBank leaves out; direction not checked). With pb12: found +33, extra +73.
      Risk: on the 32 rows a wrong pick costs 10 to 90 extra steps and finds nothing, so the call must be able to say none.
3. No third proposal. Every other general change I replayed finds 0 or adds many times what it finds.

## Job 60 map choice
Its `pick_map` still needs the target in the title or `own_map`, so it does not reach pb3 or pb12. It does not skip a map
with no reactions unless another map ranks above it (not replayed for pb13 and pb15).

## Limits
- Replays add frame steps to finished runs; later passes (lookups, rejoin, off_route, SBML) were not rerun.
- "Extra" is not "wrong". Only the pb12 list and a read of the pb3 and pb15 lists were judged.
- Direction and "gold odd" labels are hand labels (lists in `classify.py`).
- KEGG candidates are reactions with both main compounds (stereo variants by name); gold compounds with no KEGG id and a
  generic name can be missed. Reactome only for human and Arabidopsis.
- Unit tests not run: no code changed, worktree wt65 clean.

## Files (C:/t/slimfetch/j65/), run with `bash run.sh <label> <script>`
absent.py, gather.py (facts.json, one KEGG request a second, cache in j65/cache), classify.py (absent_steps.csv),
rev.py, orient60.py, idmerge.py, sim.py, sim_lib.py, gate.py, extras.py, look.py, common.py.

## ERRORS.md row A47 (text only, not committed)
| A47 | PathBank steps absent from the output | Job 65 on 26901be9: 235 absent (pb tuning 179, scored 56) | 44 steps: no KEGG map read though the organism has the gene (name does not match the title, or the first title holds the word and has no reactions, kegg.py:138-139); 17 written the wrong way (`orient._keep` never turns a solid map step on the arrow alone); 48 gold odd; 34 no source; compound identity merge worth 0 found | proposals in C:/t/slimfetch/j65/RESULT.md: job 60's orient; choose a map when the name finds none (pb12 +8/+4; pb3, pb15 upper bound +25/+69) | open |
