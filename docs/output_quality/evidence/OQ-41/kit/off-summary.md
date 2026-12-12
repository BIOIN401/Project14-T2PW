# Output Quality check kit: oq41-kit2-off

    tree: C:/t/oq/OQ-41-kit
    sha: 7865d9d07fece2549c26387127f65da16ded65fc
    runs: C:/t/vis-runs/oqkit/runs-study.tsv
    --- git status --porcelain

Rhea anchoring (stages.json of each pathway):

- biotin: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 9 reactions, 1 anchored specific, 1 anchored generic, 7 not anchored, 6 participants added
- irinotecan: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 8 reactions, 0 anchored specific, 0 anchored generic, 8 not anchored, 0 participants added
- urea_cycle: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 25 reactions, 14 anchored specific, 0 anchored generic, 11 not anchored, 35 participants added
- artemisinin: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 12 reactions, 2 anchored specific, 0 anchored generic, 10 not anchored, 4 participants added

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates (+ class-record warnings) | 6 unbalanced: anchored errors / not anchored info | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| biotin | recall 83.3% / wrong 1 / completion equals 2, not anchored 4, partial 0, incomplete 0, wrong 0, missing 1 / added-wrong 0 / must-not 0 / reference problems 0 | 6 | 2 (2 molecules) | 1 | 5 | 0 / 3 | 1 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 33 | 4 | 15 | 13 | 4327c54494 |
| irinotecan | recall 87.0% / wrong 1 / completion equals 3, not anchored 5, partial 0, incomplete 0, wrong 0, missing 0 / added-wrong 0 / must-not 0 / reference problems 0 | 0 | 36 (16 molecules) | 0 | 2 | 0 / 7 | 1 | 0 | 7 / 0 / 0 / ok (spine) | 0 of 28 | 6 | 39 | 14 | 49749655a4 |
| urea_cycle | recall 37.7% / wrong 1 / completion equals 10, not anchored 3, partial 0, incomplete 0, wrong 0, missing 5 / added-wrong 1 / must-not 0 / reference problems 0 | 13 | 1 (1 molecules) | 4 | 8 | 0 / 1 | 7 | 0 | 9 / 3 / 0 / ok (bands) | 0 of 122 | 2 | 33 | 12 | 807505d3b5 |
| artemisinin | recall 73.9% / wrong 1 / completion equals 4, not anchored 5, partial 0, incomplete 0, wrong 0, missing 1 / added-wrong 0 / must-not 0 / reference problems 0 | 9 | 65 (22 molecules) | 0 | 0 | 0 / 2 | 0 | 0 | 0 / 1 / 0 / ok (cell) | 0 of 29 | 0 | 74 | 1 | ec7c06a022 |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 104 | 0 | 0 |
| invariants:duplicate_step | 15 | 0 | 0 |
| invariants:duplicate_step_main | 0 | 5 | 0 |
| invariants:near_duplicate_names | 0 | 2 | 0 |
| invariants:place_gap | 7 | 0 | 0 |
| invariants:place_label | 2 | 0 | 0 |
| invariants:repeated_row | 0 | 2 | 0 |
| invariants:sbml_layout | 0 | 0 | 4 |
| invariants:shared_identifier | 0 | 1 | 0 |
| invariants:stoichiometry_not_stated | 0 | 4 | 0 |
| invariants:transport_without_transporter | 0 | 12 | 0 |
| invariants:unbalanced_step | 0 | 0 | 13 |
| model_vs_drawing | 28 | 12 | 0 |
| names | 5 | 2 | 0 |

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
