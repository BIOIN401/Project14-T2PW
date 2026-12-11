# Output Quality check kit: oq50-head5d

    tree: C:/t/oq/OQ-50
    sha: d5d0722561a916d77a76e1e2654e75bba1f66fc3
    runs: C:/t/vis-runs/scratch/oq/OQ-50/runs-study5.tsv
    --- git status --porcelain

Rhea anchoring (stages.json of each pathway):

- biotin: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 9 reactions, 1 anchored specific, 1 anchored generic, 7 not anchored, 6 participants added
- irinotecan: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 8 reactions, 0 anchored specific, 0 anchored generic, 8 not anchored, 0 participants added
- urea_cycle: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 25 reactions, 14 anchored specific, 0 anchored generic, 11 not anchored, 35 participants added
- artemisinin: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 12 reactions, 2 anchored specific, 0 anchored generic, 10 not anchored, 4 participants added
- irinotecan_live: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 3 reactions, 0 anchored specific, 0 anchored generic, 3 not anchored, 0 participants added

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates (+ class-record warnings) | 6 unbalanced: anchored errors / not anchored info | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| biotin | no reference | 6 | 0 | 0 | 4 | 0 / 2 | 0 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 33 | 4 | 10 | 9 | 0c3555ecc0 |
| irinotecan | no reference | 0 | 0 | 0 | 2 | 0 / 7 | 0 | 0 | 16 / 0 / 0 / ok (cell) | 0 of 28 | 6 | 2 | 14 | e68f517e77 |
| urea_cycle | no reference | 13 | 0 | 0 | 5 | 0 / 1 | 7 | 0 | 11 / 6 / 1 / ok (cell) | 0 of 122 | 2 | 25 | 12 | d3eea992ca |
| artemisinin | no reference | 9 | 0 | 0 | 0 | 0 / 2 | 0 | 0 | 0 / 0 / 0 / ok (cell) | 0 of 29 | 0 | 9 | 1 | bb0783429a |
| irinotecan_live | no reference | 0 | 0 | 0 | 0 | 0 / 3 | 2 | 0 | 5 / 0 / 0 / ok (bands) | 0 of 12 | 3 | 2 | 10 | 5c280825fb |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| invariants:duplicate_step | 11 | 0 | 0 |
| invariants:duplicate_step_main | 0 | 5 | 0 |
| invariants:place_gap | 7 | 0 | 0 |
| invariants:place_label | 2 | 0 | 0 |
| invariants:repeated_row | 0 | 2 | 0 |
| invariants:shared_identifier | 0 | 1 | 0 |
| invariants:stoichiometry_not_stated | 0 | 5 | 0 |
| invariants:transport_without_transporter | 0 | 15 | 0 |
| invariants:unbalanced_step | 0 | 0 | 15 |
| model_vs_drawing | 28 | 18 | 0 |

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
