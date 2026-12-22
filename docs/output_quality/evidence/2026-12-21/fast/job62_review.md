**Job 62 (slim/fetch-j62, slim/fetch-j62c on 1134335a): REQUEST CHANGES.** The spontaneous rule finds a PathBank step on the current code and must stay. The rest is mostly sound.

| commit | verdict |
|---|---|
| 91313d56 spontaneous | **REQUEST CHANGES**: keep the rule |
| 593c6e91 one-sided | APPROVE (rebase it on the kept rule) |
| 314a8a7a bridge, follow-back, record | **REQUEST CHANGES**: the bridge may go; it also deletes the spontaneous rule's home and a recorded check |
| f30d2621 pick-up | APPROVE WITH CONDITIONS: ship it, correct its text (finding 4) |
| 3117d886 unused code | APPROVE |
| c83a68bf ERRORS A45 | REQUEST CHANGES: wrong numbers and reasons (findings 1, 3, 4) |
| 705a6816 OpenAlex | Code APPROVED; shipping waits for the plant rerun |

**High**
1. **The spontaneous rule fires and is right.** Row s_heme (Porphyrin metabolism), R03166, hydroxymethylbilane to uroporphyrinogen I. I took the saved run, made its own-map gene steps solid as the frame now does, then ran the real code: **18/21 found with the rule, 17/21 without, 12 extra both ways**. It fires on the base code too, so job 60 is not needed. The "0 fired in 46 runs" had no heme row, because the set32 baseline was not finished. Live m58 s_heme will confirm it. Fix: keep `free_steps` and what it calls.

**Medium**
2. **Rule 9: a recorded check is gone, and the report does not list it.** `promote` tested possible KEGG steps for an organism gene (KEGG orthologs, else EC) and for KEGG's written direction, and saved the result in `run["kegg_promote"]`. In 84 post-58 runs: 1000 no gene, 32 wrong direction, 3 refused. Nothing else records the ortholog result. Keep `gene_test` and its record, best as a check on the step.
3. **"No later step promotes a possible step" (kegg_solid.py docstring, A45) is false.** `kegg_split.py:276-278` does: 24 cases in the saved post-58 runs (repeats included), 2 of them connect steps. So "only promoted steps fed" the follow-back in `quote_org.py` is false too: it fired once in the v2 plant runs, where nothing was promoted. Restore it or give the true reason; its docstrings still describe it.
4. **Pick-up text.** I cannot reproduce "96 dashed steps": the coder's own table says 60, my rerun 62. "Nothing can make them solid" is false: split did, on a hold row. The claimed 1 extra saved is not real, because split adds that step itself. The true solid change is 0/0.

**Should f30d2621 ship? Yes.** No PathBank step is lost. Of 32 scored picks in post-58 runs, 0 are right as written and 13 are PathBank steps drawn backwards, each already shown the right way. Turning them adds nothing. Hold rows: 17 picks, 0 right.
My labels for the 34 different non-hold picks: 0 in PathBank; 12 real with an organism gene but beside the pathway (closest: R09531 in spermine, R00369 in serine); 5 backwards (R00351, R01196, R01456, R01457, R03724); 17 with no gene, held by ruling or running the other way in plants. Reactome was not queried. Job 61's judged sample holds none of the real ones I searched for.

**Reach after job 60** (its code, real `promote`, 263 saved runs and 173 name-only frames): bridge 0, one-sided 0, spontaneous 1 (heme). Bridge and one-sided need an own-map step with an ortholog gene but no EC gene; that is rare (R03383 in pb36 row 9) and it did not chain.

**Replay honesty.** The coder's table reproduces: the old set is identical, the new set grew to 49 scored rows (680/1194, extra 576). Orient hides nothing for the deletions, since it still runs at the same point and no saved post-58 run promoted a step. The "keep" rows are estimates, because later stages were not rerun. The new set repeats pathways (84 runs, 58 different), so its totals are not a score.

**Merges.** With build-kdfkfd: ERRORS.md only. With fetch-j60: ERRORS.md, `kegg_solid.py`, `test_kegg_solid.py`; job 60's test still calls `make_solid`. Resolved in scratch, both pass (344 and 346). fetch-j62c merges cleanly with both.

**OpenAlex.** Counts confirmed: 4 full texts (rows 15, 24, 60, 71) came only through it, and m58 g_60 still uses it. If UNPAYWALL_EMAIL is set only for the rerun, the comparison measures two changes. Run those four rows with and without it.

**Lines.** j62: `t2pw_slim/` +70/-484, `tests/` +10/-101 (summed per commit). j62c: `t2pw_slim/` +10/-58, `tests/` +15/-33. Unit tests 343 and 349, 0 survivors. No file over 400 lines, no new names or ids, no new mocks.
**Product owner:** the address for UNPAYWALL_EMAIL; whether the gene record in finding 2 may go despite rule 9.

## Final check, slim/fetch-j62 at 951ac2f0 against slim/build-kdfkfd: **APPROVE** (two text fixes, not blocking)
1. **Restored behaviour is unchanged.** I ran `promote` from both trees on 155 post-58 runs (19 of them live job 60) and 84 name-only frames. `no_gene` and `wrong_direction` are equal in every case, and spontaneous fires on the same step in both. The live m58 s_heme run now confirms R03166 solid. `quote_org.py` is identical to build. The record loses `not_chained` (steps that passed both tests) and the bridge and one-sided entries in `refused` (4 cases).
2. **`own_map` is the merged code**, only docstrings differ in `kegg_solid.py`. A comparison of the code with comments and docstrings removed leaves only moved code, dead code, bridge, one-sided and the pick-up.
   - Bridge and one-sided promoted nothing in any live post-58 or job 60 run. In live order (own-map gene steps already solid) both trees agree on all 291 runs. They fire only on m58 and j58 folate and pb36 row 14 as saved before job 60 (8 reactions); live job 60 has 7 of those solid from the frame, and R01221 stays possible in both trees.
   - Steps that leave, scored m58 and job 60 rows, all dashed: R01815 R02078 (catecholamine), R01456 R01457 R03724 (cholesterol), R00351 R01196 (citric acid), R01884 R07420 (creatine), R01274 (fatty acid), R08701 (folate), R00410 (lysine), R04150 (phylloquinol), R01321 R09538 (sphingolipid), R00575 R01086 R02282 (urea). Solid found and extra on non-hold rows: 0/0.
   - Hold rows: 10 picks leave, 1 of them solid; by the code, split makes that step itself.
3. **Text, nearly true.** Fix (a) the `unchemical` docstring in `kegg_hold.py` and the comment in `test_orient.py:47`: `kegg_promote` still uses that check. (b) A45 and RESULT.md say no PathBank step is shown only by a pick. The scorer counts one on s_urea (R00575 matched to PathBank's glutaminase step). That is a loose match, not the same reaction, but say so. RESULT.md still says 347 tests and "nothing merged".
4. **Unit tests:** 350 passed, 0 survivors, on the branch and on its merge with build head e91c26fd. That merge is clean. Merge it, do not copy the tree: the branch lacks e91c26fd's docs. Lines: `t2pw_slim/` +93/-314, `tests/` +16/-67.
