# Output Quality check kit: oq00c-int-oldref

    tree: C:/t/vis-runs/scratch/oq/OQ-00c/wt-int
    sha: 15316a6524e08b6d797cf85d3f9f771a3322fa2f
    runs: C:/t/vis-runs/oqkit/runs-study.tsv
    --- git status --porcelain

Rhea anchoring (stages.json of each pathway):

- biotin: anchoring OFF (anchoring off (OQ_RHEA_ANCHORING=0)); cache C:/t/vis-runs/oqkit/rhea_cache, 635 files
- irinotecan: anchoring OFF (anchoring off (OQ_RHEA_ANCHORING=0)); cache C:/t/vis-runs/oqkit/rhea_cache, 635 files
- urea_cycle: anchoring OFF (anchoring off (OQ_RHEA_ANCHORING=0)); cache C:/t/vis-runs/oqkit/rhea_cache, 635 files
- artemisinin: anchoring OFF (anchoring off (OQ_RHEA_ANCHORING=0)); cache C:/t/vis-runs/oqkit/rhea_cache, 635 files

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates (+ class-record warnings) | 6 unbalanced: anchored errors / not anchored info | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| biotin | recall 78.9% / wrong 1 / completion equals 1, not anchored 0, partial 0, incomplete 5, wrong 0, missing 1 / added-wrong 0 / must-not 1 / reference problems 0 | 0 | 2 (2 molecules) | 1 | 5 | 0 / 5 | 1 | 0 | 0 / 0 / 0 / ok (spine) | 0 of 27 | 4 | 9 | 18 | 4a2ff0ac3f |
| irinotecan | recall 80.0% / wrong 2 / completion equals 1, not anchored 0, partial 0, incomplete 6, wrong 0, missing 0 / added-wrong 0 / must-not 0 / reference problems 4 | 0 | 36 (16 molecules) | 0 | 2 | 0 / 7 | 1 | 0 | 7 / 0 / 0 / ok (spine) | 0 of 28 | 6 | 39 | 14 | b3f354b067 |
| urea_cycle | recall 53.4% / wrong 4 / completion equals 4, not anchored 0, partial 5, incomplete 4, wrong 1, missing 1 / added-wrong 3 / must-not 0 / reference problems 5 | 0 | 1 (1 molecules) | 4 | 3 | 0 / 1 | 7 | 0 | 8 / 1 / 0 / ok (cell) | 0 of 87 | 2 | 15 | 21 | 6cf3a13272 |
| artemisinin | recall 76.0% / wrong 1 / completion equals 2, not anchored 0, partial 1, incomplete 7, wrong 0, missing 1 / added-wrong 0 / must-not 0 / reference problems 0 | 0 | 57 (18 molecules) | 0 | 0 | 0 / 4 | 0 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 25 | 0 | 57 | 8 | 3ec5cbd6eb |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 96 | 0 | 0 |
| invariants:duplicate_step | 10 | 0 | 0 |
| invariants:duplicate_step_main | 0 | 7 | 0 |
| invariants:near_duplicate_names | 0 | 2 | 0 |
| invariants:place_gap | 7 | 0 | 0 |
| invariants:place_label | 2 | 0 | 0 |
| invariants:repeated_row | 0 | 2 | 0 |
| invariants:sbml_layout | 0 | 0 | 4 |
| invariants:shared_identifier | 0 | 1 | 0 |
| invariants:stoichiometry_not_stated | 0 | 4 | 0 |
| invariants:transport_without_transporter | 0 | 12 | 0 |
| invariants:unbalanced_step | 0 | 0 | 17 |
| model_vs_drawing | 0 | 31 | 0 |
| names | 5 | 2 | 0 |

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
