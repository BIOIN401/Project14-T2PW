# Output Quality check kit: oq-base5

    tree: C:/t/oq/OQ-00a
    sha: 12155915fe006682ae4556e103cce2beb8643ed6
    runs: C:/t/vis-runs/oqkit/runs-study.tsv
    --- git status --porcelain

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates | 6 unbalanced (info) | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| biotin | no reference | 0 | 2 (2 molecules) | 1 | 5 | 5 | 1 | 0 | 2 / 0 / 0 / ok (spine) | 0 of 27 | 4 | 9 | 18 | d6edbf2331 |
| irinotecan | no reference | 0 | 36 (16 molecules) | 0 | 2 | 7 | 1 | 0 | 4 / 0 / 0 / ok (spine) | 0 of 28 | 6 | 39 | 14 | f0483ec8dc |
| urea_cycle | no reference | 2 | 3 (3 molecules) | 4 | 3 | 1 | 7 | 0 | 6 / 1 / 0 / ok (cell) | 0 of 87 | 2 | 19 | 20 | cb5c7194a2 |
| artemisinin | no reference | 0 | 57 (18 molecules) | 0 | 0 | 4 | 0 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 25 | 0 | 57 | 8 | 39aff7f6d8 |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 98 | 0 | 0 |
| invariants:duplicate_step | 10 | 0 | 0 |
| invariants:duplicate_step_main | 0 | 4 | 0 |
| invariants:near_duplicate_names | 0 | 2 | 0 |
| invariants:place_gap | 7 | 0 | 0 |
| invariants:place_label | 2 | 0 | 0 |
| invariants:repeated_row | 0 | 2 | 0 |
| invariants:shared_identifier | 0 | 1 | 0 |
| invariants:stoichiometry_not_stated | 0 | 4 | 0 |
| invariants:transport_without_transporter | 0 | 12 | 0 |
| invariants:unbalanced_step | 0 | 0 | 17 |
| model_vs_drawing | 2 | 33 | 0 |
| names | 5 | 2 | 0 |

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
