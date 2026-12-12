# Output Quality check kit: oq00c-int-merged

    tree: C:/t/vis-runs/scratch/oq/OQ-00c/wt-int
    sha: 15316a6524e08b6d797cf85d3f9f771a3322fa2f
    runs: C:/t/vis-runs/oqkit/runs-study.tsv
    --- git status --porcelain

Rhea anchoring (stages.json of each pathway):

- biotin: no anchoring block (no stages.json, or the pathway failed)
- irinotecan: no anchoring block (no stages.json, or the pathway failed)
- urea_cycle: no anchoring block (no stages.json, or the pathway failed)
- artemisinin: anchoring OFF (anchoring off (OQ_RHEA_ANCHORING=0)); cache C:/t/vis-runs/oqkit/rhea_cache, 635 files

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates (+ class-record warnings) | 6 unbalanced: anchored errors / not anchored info | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| biotin | **FAILED**: TypeError: unhashable type: 'list' | - | - | - | - | - | - | - | - | - | - | - | - | - |
| irinotecan | **FAILED**: TypeError: unhashable type: 'list' | - | - | - | - | - | - | - | - | - | - | - | - | - |
| urea_cycle | **FAILED**: TypeError: unhashable type: 'list' | - | - | - | - | - | - | - | - | - | - | - | - | - |
| artemisinin | recall 70.8% / wrong 1 / completion equals 3, not anchored 0, partial 0, incomplete 6, wrong 0, missing 1 / added-wrong 0 / must-not 0 / reference problems 6 | 0 | 57 (18 molecules) | 0 | 0 | 0 / 4 | 0 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 25 | 0 | 57 | 8 | 3ec5cbd6eb |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 57 | 0 | 0 |
| invariants:sbml_layout | 0 | 0 | 1 |
| invariants:stoichiometry_not_stated | 0 | 1 | 0 |
| invariants:unbalanced_step | 0 | 0 | 4 |
| model_vs_drawing | 0 | 7 | 0 |

**FAILED pathways (no numbers): biotin, irinotecan, urea_cycle.** See `<slug>/error.txt`.

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
