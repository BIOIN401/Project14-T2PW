# Job 78: direction of solid steps (after review)

Head 3d718536 on slim/fetch-j78: eca4d786, merge of slim/build-kdfkfd c2248908, 0c54f1cb (review conditions 1 and 2), 3d718536 (late join).
Against c2248908: `t2pw_slim/` +54 -20 (orient.py +52 -18, run.py +2 -2, run.py stays 400 lines). `tests/` +37 -1.
Unit tests 380 passed, 0 survivors. No model call, no live run. Hold rows and .env not opened.

## Built
1. A side made only of currency is judged with all its compounds (arrow and route). Modules judge a step only when both sides have a main compound.
2. KEGG modules that all run a step one way outrank an arrow that says the opposite.
3. Two solid mirror steps (all molecules but water and H+, places not different) become one: the one KEGG runs against is dashed, else the
   later database step. Never a step KEGG agrees with, never a step with any non-database evidence. Runs in `run.py` after "quote organism".

## All 106 saved rows, base orient against the fixed code (change in counts, `sim2.py`)
| set | solid found | solid extra | dashed found | dashed extra |
|---|---|---|---|---|
| fresh24 | +2 | -4 | 0 | +2 |
| dev24 | +1 | -2 | 0 | +1 |
| pb36 | -2 | -7 | +3 | +8 |
| set32 | 0 | -1 | +1 | +1 |
| all | +1 | -14 | +4 | +12 |
This runs both passes on the final saved payload (j77 base replay where there is one, else the saved run). It is not a full replay.

## Full replays before and after the move (merged code, `replay.sh`, `ba.py`)
| row | before the move | after | change |
|---|---|---|---|
| fresh 221 | 3 / 17 | 3 / 16 | r26 dashed |
| pb36 7 | 30 / 12 | 30 / 11 | r6 dashed |
| set32 glutathione | 9 / 23 | 9 / 23 | r70 dashed, marks same |
| set32 ketone | 5 / 12 | 5 / 12 | none (r24 joined both ways; r26 is not in this replay, 3 model replies were not cached) |
(found / extra, solid.) No found step lost. Every kept step is still solid. No pair with two different known places was joined.
The earlier full replays (eca4d786) confirmed the turns: fresh24 found 83 -> 85 on 23 rows (224 fails on a missing model reply), dev24 77 -> 78 on 15 rows.

## Every changed step, read by hand
Solid turned, 6:
| row, step | now runs | verdict |
|---|---|---|
| fresh 214 r14 | nitrite -> ammonia | right; found +1 |
| fresh 214 r13 | hydroxylamine -> ammonia | right |
| fresh 214 r20 | CO2 -> bicarbonate | reversible, either way; found +1 |
| dev 117 r8 | sulfite -> sulfide | right; found +1 |
| pb36 5 r63 | guanine + PRPP -> GMP | right (salvage); PathBank writes the reverse, found -1 |
| set32 folate r14 | methionine + ATP -> SAM | right |
pb36 6 r20 (nucleoside diphosphate kinase) is no longer turned (condition 1).

Solid dashed, 18 (the reverse stays solid):
| row, step | dashed direction | verdict |
|---|---|---|
| fresh 204 r35 | BH2 -> sepiapterin | right |
| fresh 221 r26 | ethanol -> acetaldehyde | right for this route; the paper states the reduction |
| fresh 203 r83 | aspartate transaminase reverse | reversible, one step now |
| dev 124 r22 | NaMN -> quinolinate | right |
| pb36 3 r24 | malate -> fumarate | right for the TCA cycle; PathBank writes the reverse, found -1 |
| pb36 4 r64, r83, r98 | reverses of Ru5P -> Xu5P, F6P -> G6P, Ru5P -> R5P | right |
| pb36 4 r65, r66, r67 | one of each transketolase / transaldolase pair | reversible. PathBank draws two of the three pairs KEGG's way (r34, r21 kept) and the third the other way (r20 kept, r67 dashed) |
| pb36 7 r6 | 4-hydroxyphenylpyruvate -> tyrosine | right for tyrosine breakdown |
| pb36 14 r53, r54, r55 | ligation with no ATP, dehydration, re-oxidation | right |
| glutathione r70 | GSH -> GSSG by the reductase | right |
| ketone r24 | hydroxybutyrate -> acetoacetate | both directions are real; one step now |
| ketone r26 | thiolase, second copy | reversible; the paper's step stays |
Possible steps turned: dev 108 r49, dev 121 r30, pb36 21 r16, cysteine r11. All right by the enzyme.
No solid step that is wrong was added. Nothing is removed.

## Item 2: the 11 "ours backwards" steps
Fixed: 214 r13, r14, r20 (currency side), 117 r8 (module over arrow). Not fixed: 106 r29, 111 r17, 217 r11 (written order, no KEGG
direction); 103 r7, 215 r29, r46 (reversible); 106 r37 (merge.py).

## Dropped
- Letting the surrounding chain decide: with both ends required it turns nothing; looser forms turn mostly forward enzymes backwards.
- Setting `reversible` on the kept step: it would claim reversibility for hydrolases.

## Open
- The checks stage (`off_route`) runs after the join and can dash a paper-only neighbour step. If that step was the one kept, neither direction
  stays solid. 0 cases in the replays run here.

## ERRORS row (text for slim/ERRORS.md)
| A59 | Solid database steps written backwards or twice | Job 75 causes W (11 steps); A50 (a) | (1) a side of only ammonia or CO2 gave orient no id, so it was never judged; (2) a module was not asked when a map arrow spoke; (3) a reverse copy counted as route support, so both directions stayed solid | job 78: judge such a side on all its compounds (arrow only); unanimous modules outrank an opposite arrow; `orient.one_way`, after "quote organism" in run.py, keeps one of two mirrored solid steps. 106 saved payloads: found +1, extra -14 (two PathBank backward steps lost, three gained). Limits: written-order steps with no arrow or module stay; reversible pairs keep KEGG's order; off_route runs later and could dash the kept step | part |

## Note on method
I once started the dev24 replay while the fresh24 replay was still running. I stopped the second by its PID and reran it.

## Scripts (C:/t/slimfetch/j78/)
run.sh, runmid.sh, unit.sh, common.py, full.py, measure.py, measure2.py, pairs.py, apply.py, orient_old.py, orient_mid.py, sim2.py, replay.sh,
ba.py, revert.py, keeper.py, cmp.py, edit*.py. Replay outputs in C:/t/j78/full/.
