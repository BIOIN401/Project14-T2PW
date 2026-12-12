# Output Quality check kit: oq70-k3

    tree: C:/t/oq/OQ-70
    sha: 9cc37748ba7af9333f5c801733ad8710be430f36
    runs: C:/t/vis-runs/oqkit/runs-study.tsv
    --- git status --porcelain

Rhea anchoring (stages.json of each pathway):

- biotin: no anchoring block (no stages.json, or the pathway failed)
- irinotecan: no anchoring block (no stages.json, or the pathway failed)
- urea_cycle: no anchoring block (no stages.json, or the pathway failed)
- artemisinin: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 12 reactions, 2 anchored specific, 0 anchored generic, 10 not anchored, 4 participants added

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates (+ class-record warnings) | 6 unbalanced: anchored errors / not anchored info | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| biotin | **FAILED**: TypeError: unhashable type: 'list' | - | - | - | - | - | - | - | - | - | - | - | - | - |
| irinotecan | **FAILED**: TypeError: unhashable type: 'list' | - | - | - | - | - | - | - | - | - | - | - | - | - |
| urea_cycle | **FAILED**: TypeError: unhashable type: 'list' | - | - | - | - | - | - | - | - | - | - | - | - | - |
| artemisinin | recall 70.8% / wrong 1 / completion equals 5, not anchored 4, partial 0, incomplete 0, wrong 0, missing 1 / added-wrong 0 / must-not 0 / reference problems 6 | 9 | 65 (22 molecules) | 0 | 0 | 0 / 2 | 0 | 0 | 0 / 1 / 0 / ok (cell) | 8 of 29 | 0 | 74 | 0 | 3feedd3223 |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 65 | 0 | 0 |
| invariants:sbml_layout | 0 | 0 | 1 |
| invariants:stoichiometry_not_stated | 0 | 0 | 1 |
| invariants:unbalanced_step | 0 | 0 | 2 |
| model_vs_drawing | 9 | 0 | 0 |

**FAILED pathways (no numbers): biotin, irinotecan, urea_cycle.** See `<slug>/error.txt`.

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
