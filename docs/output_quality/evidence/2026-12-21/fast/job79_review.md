# Job 79 review (f3f8046c on d28f029f): APPROVE, merge as it is

**Numbers, rerun by me.** fresh24 solid 83/197 to 84/193, dashed 53/226 to 55/225 (coder's row marks summed again).
Offline replays of 204, 213, 220, s_spermidine, s_plastoquinol, s_phaseic on the branch give the coder's marks.
Unit tests 372 passed, 0 survivors in every run. Lines: `t2pw_slim/` +15 -7, `tests/` +19 -0. kegg.py 387 lines.
No name or id added to the code paths, no `t2pw` import, no mocks, only the brief's files.

**New solid steps, my labels.** Right: 2 (213, RutA and RutB). Real, not in PathBank: 1 (arginase, s_spermidine). Wrong: 0.

## The four questions
1. **By-product rule: safe on every saved name.** 211 distinct names in all saved runs under `C:/t/fast` (hold rows
   left out): picks change on 5 (Aspartate, Glutamate, Nitrogen, Sulfur, Urea cycle), and no good module is lost.
   Over KEGG's full list (583 modules) a neutral name about a product can lose a good one: chorismate (M00022),
   phytate (M00132), acetate (M00579), urate (M00958, M00959), ammonia (M00175). No saved name is one of these.
   The map and the modules found from the compounds are still tried. Accept as a known limit in the A60 row.
2. **205: the lost step is right biology, and the loss is justified.** P5C to glutamate semialdehyde to glutamate is real
   human chemistry and matched one PathBank step. It came in with proline degradation. PathBank's one-step form stays
   dashed. Lost 1 found, removed 4 solid extras (3 histidine, 1 proline), all real but of other pathways.
3. **213: the two routes together are misleading, but the job did not cause it.** The 4 reductive steps were already solid
   in base. E. coli lacks the last gene of that route. A general rule does exist, see finding 1.
4. **pb36: confirmed.** The 26 tuning rows have the same picks, and none reads a module under a model's names.

## Findings (none blocks the merge)
1. MEDIUM, follow-up job. `backbone.py:41`: a first module held in part stays solid beside a whole one for the same route.
   Rule: skip it when a whole module has the same fixed end (the start for a breaking name, the product for a making name).
   Uracil modules share their start, so M00046 goes. M00133 makes spermidine and M00134 putrescine, so M00133 stays.
   My scratch replay: 213 goes 2/4 to 2/0 solid, 2/4 to 2/1 dashed; the other five rows do not change.
   About 6 lines, in `C:/t/slimfetch/j79rev/patch.py`. It fires on one saved row only, so it needs its own review.
2. LOW. s_spermidine: the new solid step is arginine + H2O => ornithine, with no urea. Base had it dashed and complete. The
   cause is the older alternatives rule (R00551, R13308), reached by the new module read. RESULT.md does not say so.
   The set32 gain 4/11 to 4/10 is not real: two loop calls missed the cache in the replay.
3. LOW. `backbone.py:43-46`: `frame()` catches a KEGG outage between further modules, this path does not. If the third
   module fails, `run["kegg"]` names the second. Steps stay and a warning is written. Only the label is wrong.
4. LOW, delete. `kegg.py:51`: `bool(bio or deg or ...)` is not needed, `"biosynthesis" in mname.lower()` is enough. Same picks
   for every product and subject in KEGG's list under 7 name forms.
5. NOTE, older than this job. 214 draws nitrite reductase backwards (ammonia to nitrite), solid, before and after.

**Limits.** 205 and 214 were not replayed again; I compared the saved outputs. Their loop calls missed the cache, so a
live run can differ. My module list script wrote one KEGG page (`list/module`) to the ignored `slim/.cache`.
**Product owner:** nothing to decide.

## Second commit 07110c61: APPROVE
Same logic as my patch, and the coder's 213 marks (2/0 solid, 2/1 dashed) equal my scratch replay. By reading: both whole or
both part, no shared end, or an empty route or product list skips nothing; a name with no fixed end returns before the rule.
Tests: 374 passed, 0 survivors. They test the skip, none whole, and different ends; each fails if the start and product ends
are swapped. Both whole and an empty entry are not tested. Lines: `t2pw_slim/` +21 -10, `tests/` +18 -0.
LOW, one way to lose the only good module: `whole` checks genes by KO, `_frame` by EC. If a whole module has KO genes but
no EC match, `_frame` drops it (or draws it dashed) and its part rival is already skipped. No saved row does this.
LOW: the whole check now runs before the first module is read, so a KEGG outage there loses that module too, with a warning.
