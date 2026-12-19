# Slim test set: gold scores before and after job 14

These are the 12 rows of `slim/tests/set/set.csv`. Each was run by `slim/checks_live/pathways.py` and scored by
`tests/set/run_set.py --score-only` against the PathBank gold in `slim/tests/gold/`.

| run | code | wall time | output |
|---|---|---|---|
| Baseline | `8984dba4` (job 13, before job 14) | 2,951 s | `C:/t/live-checks/base13.out` |
| After | `8fb27c50` (job 14) | 410 s | `C:/t/live-checks/after14.out` |

The "after" run was fast because the model answers were cached. Its extraction is therefore identical to the
baseline, and every change below comes from the job 14 code. Both runs went through `bounded_run.py` with 0
survivors. Both exit 1, because taurine fails (see below).

A gold step counts as found when one stated or filled run reaction has one of its main inputs and one of its main
outputs. Molecules match by name, ChEBI, KEGG compound or PathWhiz compound id. A row passes at half or more.

| key | input | gold id | gold steps | baseline found | after found | steps / filled / possible (after) |
|---|---|---|---|---|---|---|
| shikimate | PMID 38170905 | PW012867 | 7 | 6 (pass) | 6 (pass) | 46 / 0 / 3 |
| caffeine | PMID 22293536 | PW000015 | 12 | 4 | **5** | 6 / **1** / 1 |
| spermidine | PMID 19603518 | PW000037 | 5 | 3 (pass) | 3 (pass) | 11 / 0 / 0 |
| aba | PMID 30463231 | PW012879 | 5 | 3 (pass) | 3 (pass) | 14 / 0 / 0 |
| catecholamine | PMID 31390824 | PW000017 | 4 | 2 (pass) | 2 (pass) | 6 / 0 / 0 |
| carotenoid | PMID 33530294 | PW123846 | 41 | 0 | 0 | 4 / 0 / 0 |
| carnitine | by name | PW000016 | 5 | 1 | 1 | 10 / 0 / 7 (abstract only) |
| taurine | by name | PW000038 | 9 | 0 (run failed) | 0 (run failed) | - |
| histamine | by name | PW000043 | 18 | 2 | 2 | 3 / 0 / 0 |
| creatine | by name | PW000010, trimmed to 3 | 3 | 1 | 1 | 3 / 0 / 0 (abstract only) |
| urea | by name | PW000162 | 9 | 4 | 4 | 13 / 0 / 0 |
| heme | PMID 32121449 | PW000158 | 21 | 9 | 9 | 14 / 0 / 0 |
| **total** | | | **139** | **35** | **36** | 5 of 12 pass in both runs |

## What job 14 changed

- **Caffeine, KEGG skipped-step check.** It added one filled step from module M00915: r8, paraxanthine → 7-methylxanthine
  plus formaldehyde (the CYP1A2 demethylation). That step lies between paper steps and matches the gold step
  "Paraxanthine → 7-Methylxanthine", so the score went from 4 to 5. The paper's steps were not changed.
- **End-step place guesses.** There are 2 guesses, and the baseline had 0:
  - Caffeine r8 (the new KEGG step) is drawn in Liver, from r1.
  - Creatine r1 (glycine + arginine → guanidinoacetate, AGAT) is drawn in RPTECs, the kidney proximal tubule cells, from
    t3.

  Both are biologically right. Neither changes a score, because the scorer ignores places.
- **A8, KEGG backup for any blocked paper.** No row has a mix of blocked and full-text papers, so nothing changed here.
  Carnitine and creatine are abstract-only but have no KEGG module.
- **Other rows: the skipped-step check never got as far as comparing.** Step counts are identical on every other row.
  - Shikimate M00022, aba M00372, urea M00029 and histamine M00026 have a module, but only caffeine left a
    `kegg_between` record.
  - The check runs in `stage_extract`, before the ChEBI and KEGG id lookups, so it can match our steps to the module
    only by name (KEGG names plus 3 synonyms). Paper names such as "DAHP" or "3-dehydroquinate" don't match, so fewer
    than 2 steps matched, and it stopped without a note (`kegg.py` `if between and len(hit) < 2: return {}`).
  - Caffeine worked because its names match KEGG's exactly.
  - Fix, not built: move the check after the compound id lookup and match on the KEGG compound id. Add a note when it
    stops for lack of matches.

## What looks wrong when reading output against the gold

- **Common molecules get no ChEBI id (new ERRORS row H6).** L-tyrosine, L-DOPA, L-arginine, aspartate, argininosuccinate,
  L-histidine, S-adenosylmethionine and succinate all have several exact ChEBI matches, and `compounds.py` then sets no
  id. This is the largest single cost:
  - Catecholamine misses Tyr → L-DOPA and L-DOPA → dopamine, although the run has both steps.
  - Histamine misses its histidine steps.
  - Urea misses argininosuccinate steps.
- **Carotenoid, 0/41, is a real gap.** The paper gives 4 coarse steps (GGPP → phytoene → lycopene → "a- and
  b-carotene"). The 41-step PathBank gold goes through prephytoene diphosphate, phytofluene, ζ-carotene and the cis
  isomers, so no single run step has a matching input and output.
- **Taurine fails (new ERRORS row A9).** The name search checked 30 papers, and no abstract named a step.
- **Urea r4, histidine → N-carbamoylglutamate, is wrong (new ERRORS row D7).** It is a stated step with no basis.
  Otherwise urea's core cycle is found: ornithine transcarbamylase, argininosuccinate synthetase, argininosuccinate lyase
  and arginase. Four of the five misses are the PathBank gold's side reactions (ALT, glutaminase, GDH, AST). The fifth,
  carbamoyl phosphate synthetase 1, can never match, because its only non-currency input is "Adenosine triphosphate"
  while the run's "ATP" is currency.
- **Shikimate 6/7: the one miss is an identity gap.** The run writes "pyranose DAHP → 3-dehydroquinate", and "pyranose
  DAHP" is a separate compound with no id.
- **Heme cannot pass with this paper.** The demo13 paper covers the 8 synthesis enzymes. The gold also holds breakdown,
  heme O/A and ferritin, and 11 steps are needed to pass.
- **Creatine gold is hand-trimmed.** PathBank has no human creatine pathway with SBML, so PW000010 (arginine and proline)
  was cut to its 3 creatine steps. The gold file has a `note` that says so.

The scorer's limits still stand: it does not match a step written in reverse, and one lumped run step can be credited
for several gold steps (caffeine r5).
