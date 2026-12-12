# Output Quality check kit: oq70-kbase

    tree: C:/t/oq/int
    sha: 7d0bc43eb100341cb8ec1ba8be55bfb4be5103d2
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
| artemisinin | recall 70.8% / wrong 1 / completion equals 5, not anchored 4, partial 0, incomplete 0, wrong 0, missing 1 / added-wrong 0 / must-not 0 / reference problems 6 | 9 | 65 (22 molecules) | 0 | 0 | 0 / 2 | 0 | 0 | 0 / 1 / 0 / ok (cell) | 0 of 29 | 0 | 74 | 1 | c7afcd068e |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 65 | 0 | 0 |
| invariants:sbml_layout | 0 | 0 | 1 |
| invariants:stoichiometry_not_stated | 0 | 1 | 0 |
| invariants:unbalanced_step | 0 | 0 | 2 |
| model_vs_drawing | 9 | 0 | 0 |

**FAILED pathways (no numbers): biotin, irinotecan, urea_cycle.** See `<slug>/error.txt`.

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
