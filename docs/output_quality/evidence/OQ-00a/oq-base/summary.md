# Output Quality check kit: oq-base

    tree: C:/t/oq/OQ-00a
    sha: 2ab0f09a24086f44aed56ac2b9c0354135afc8bb
    runs: C:/t/vis-runs/oqkit/runs-study.tsv

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates | 6 unbalanced (info) | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| artemisinin | no reference | 0 | 57 | 0 | 0 | 4 | 1 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 25 | 0 | 58 | 8 | 44aa077bca |
| biotin | no reference | 0 | 2 | 1 | 5 | 5 | 1 | 0 | 2 / 0 / 0 / ok (spine) | 0 of 27 | 4 | 9 | 18 | 02ed27fe1a |
| irinotecan | no reference | 0 | 36 | 0 | 2 | 7 | 3 | 0 | 4 / 0 / 0 / ok (spine) | 0 of 28 | 6 | 41 | 14 | d57fbbeda2 |
| urea_cycle | no reference | 0 | 3 | 7 | 3 | 1 | 8 | 0 | 6 / 1 / 0 / ok (cell) | 0 of 87 | 2 | 21 | 22 | ce97c05b9a |

## Findings by check (all pathways)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 98 | 0 | 0 |
| invariants:duplicate_step | 10 | 0 | 0 |
| invariants:duplicate_step_main | 0 | 4 | 0 |
| invariants:near_duplicate_names | 0 | 4 | 0 |
| invariants:place_gap | 9 | 0 | 0 |
| invariants:place_label | 4 | 0 | 0 |
| invariants:repeated_row | 0 | 2 | 0 |
| invariants:shared_identifier | 0 | 1 | 0 |
| invariants:stoichiometry_not_stated | 0 | 4 | 0 |
| invariants:transport_without_transporter | 0 | 12 | 0 |
| invariants:unbalanced_step | 0 | 0 | 17 |
| model_vs_drawing | 0 | 33 | 0 |
| names | 8 | 2 | 0 |

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
