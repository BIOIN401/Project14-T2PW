# Job 79: the wrong KEGG module is picked (branch slim/fetch-j79, commit f3f8046c, base d28f029f)

## Built
1. `kegg.modules`: for a name that says neither making nor breaking, a module passes by its product only when it is a
   biosynthesis module. Passing by subject is unchanged. Making and breaking names are unchanged.
2. `backbone.by_model_names`: after the first module, also read the other modules under those names that the organism
   has whole and that run the name's way (`also_named`, as job 72). The first module is kept.
3. `tests/unit/test_j79.py`. Unit: 372 passed, 0 survivors.
Lines: `t2pw_slim/` +15 -7 (kegg.py 387 lines), `tests/` +19 -0.

## Every module that passes by product (all saved runs of the four sets)
| Row, name | Module | Brought | New rule |
|---|---|---|---|
| 205 Glutamate Metabolism | M00045 histidine degradation | 4 steps (3 solid extra) | rejected, right |
| 205 | M00970 proline degradation | 2 module steps (1 solid extra, 1 gold) + Rhea step | rejected, mostly right |
| 205 | M00879 arginine succinyltransferase | nothing (no gene) | rejected, right |
| 214 Nitrogen Metabolism | M00529 denitrification | 4 dashed, also all on map00910 | rejected, right |
| 214 | M00973 anammox | nothing (no gene) | rejected, right |
| 203 Aspartate, 117 Sulfur | M00919, M00985 | nothing (no gene) | rejected, right |
| set32 s_urea Urea cycle | M00546 purine degradation | nothing (not whole) | rejected, right |
| set32 s_phylloquinol (biosynthesis name) | M00932 | 11 steps | unchanged, right |
No neutral name in the four sets had a good module that passed by product only.

## Scores (replay against replay; solid found/extra, dashed found/extra)
| Set | Before | After | Note |
|---|---|---|---|
| fresh24 (j77 base totals plus changed rows) | 83/197, 53/226 | 84/193, 55/225 | 205 and 213 |
| row 205 | 7/8, 15/34 | 6/4, 15/31 | |
| row 213 | 0/4, 0/2 | 2/4, 2/4 | |
| row 214 | 5/11, 4/13 | 5/11, 4/13 | pick changed to map00910 |
| dev24 | 117/257, 31/344 | same | no module pick changes |
| set32 s_spermidine (only set32 row with a change) | 4/11, 0/6 | 4/10, 0/0 | see below |
| pb36 | not replayed | same picks | no candidate changes in the list |
Replayed with no change: 203, 204, 220, 117, 121, s_plastoquinol. s_urea was replayed after change 1: no change.

## Every changed solid step, read by hand
- 205 removed: histidine to urocanate, to imidazolonepropionate, to FIGLU; proline to P5C. Real human chemistry, off
  the PathBank pathway. P5C to glutamate semialdehyde, semialdehyde to glutamate: right, held the 1 found lost;
  PathBank's one-step P5C to glutamate (R00707) stays dashed from map00250.
- 213 added: RutA and RutB steps, right (gold). Dashed added: 3 more rut steps, right; R00908 beta-alanine
  transaminase, real, not in PathBank.
- s_spermidine: arginine to ornithine dashed to solid (M00134): real (arginase), not in PathBank. The other rows that
  differ are Rhea steps from two cached-miss loop calls (gap-1, agent-2), not from the module.
- 214: glutamine synthetase (R00253, loop-found) missing from misses, right step, replay noise. The two ammonia
  oxidation rows split differently, same content. Marks unchanged.

## Dropped
- "Whole modules instead of the first with any gene" (built and replayed). On s_spermidine it took M00134 (arginine to
  putrescine, whole) in place of M00133 (part), and the spermidine and spermine synthesis of the module was gone. On 213
  it was better (0/4 to 2/0). Whole-only with no fallback would also lose 4 found on 204 and 1 on 220.
- So 213 keeps M00046's 4 solid reductive steps (not E. coli's route by job 75). Not built: a rule telling another
  route (rut) from a piece of the first (M00134). It would be fitted to these two pairs.
- Row 204 is not fixed. The model gave only folate and pteridine names, so no BH4 module is a candidate. M00126 also
  carries 4 gold GTP cyclohydrolase steps.

## ERRORS row (A60)
| A60 | A wrong KEGG module is read: "Glutamate Metabolism" read histidine and proline degradation, "Nitrogen Metabolism" read denitrification; a model-named uracil degradation read only the reductive module | `kegg.modules` let any module whose product is the word pass for a name that says neither making nor breaking; `by_model_names` never read a second module | job 79: by product only a biosynthesis module; model names also read the whole modules (rut). Replay: fresh24 solid 83/197 to 84/193, dashed 53/226 to 55/225. Tried and dropped: whole modules in place of the first (loses spermidine synthesis). Then: a module in part gives way to a whole one with the same fixed end (213 solid 2/4 to 2/0). Known limit: a neutral name about a product can lose a good module by product (chorismate M00022, phytate M00132, acetate M00579, urate M00958 and M00959, ammonia M00175); no saved name is one. Open: 204 BH4 has no name source | part |

## Scripts (`C:/t/slimfetch/j79/`)
run.sh, runbase.sh (base tree in `base/`), common.py, full.py (outputs `C:/t/j79/full/`), list.py, q.py, diff.py,
tot.py, apply.py (first form), apply2.py (final form). No model calls. Replays fetched uncached pages at most one per 2 s.

## Second commit (review findings 1 and 4)
`kegg_cpd.rivals`: under a model's names, a module held in part is skipped when a whole one shares the end the name fixes
(start for a breakdown, product for a synthesis). `bio or deg or` removed. Unit 374 passed. `t2pw_slim/` +21 -10,
`tests/` +18. Six rows replayed: only 213 changes, solid 2/4 to 2/0, dashed 2/4 to 2/1 (the 4 reductive M00046 steps
are gone, rut stays). s_spermidine keeps M00133. New totals: fresh24 solid 84/189, dashed 55/222.
This replaces the 213 limit and the "Not built" line above. It fires on one saved row only.
