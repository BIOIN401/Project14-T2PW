# Output Quality check kit: oq50-head9d

    tree: C:/t/oq/OQ-50
    sha: d5d0722561a916d77a76e1e2654e75bba1f66fc3
    runs: C:/t/vis-runs/scratch/oq/OQ-50/runs-nine.tsv
    --- git status --porcelain

Rhea anchoring (stages.json of each pathway):

- ceramide-sphingolipid: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 15 reactions, 0 anchored specific, 0 anchored generic, 3 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- chlorophyll: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 21 reactions, 0 anchored specific, 0 anchored generic, 7 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- coenzyme-a: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 11 reactions, 0 anchored specific, 0 anchored generic, 3 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- ent-item6: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 7 reactions, 0 anchored specific, 0 anchored generic, 0 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- enterobactin: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 7 reactions, 0 anchored specific, 0 anchored generic, 0 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- furochromone: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 10 reactions, 0 anchored specific, 0 anchored generic, 6 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- lipid-a: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 30 reactions, 0 anchored specific, 0 anchored generic, 9 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- menaquinone: anchoring ON, cache C:/t/vis-runs/oqkit/rhea_cache, 635 files before and 635 after; 13 reactions, 0 anchored specific, 0 anchored generic, 6 not anchored, 0 participants added; no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was
- sour-taste: anchoring ON, stage skipped: no_reactions; cache C:/t/vis-runs/oqkit/rhea_cache, 635 files

One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.

| pathway | 1 reference score | 2 payload vs drawing | 3 drawing vs SBML | 4 names | 5 duplicates (+ class-record warnings) | 6 unbalanced: anchored errors / not anchored info | 7 places | 8 SBML invalid | 9 auto drawing: crossings / backward / overlaps / selfcheck | stoichiometry stated | no transporter (warn) | errors | warnings | checks.json |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ceramide-sphingolipid | no reference | 7 | 0 | 0 | 1 | 0 / 2 | 2 | 0 | 1 / 2 / 0 / ok (bands) | 0 of 37 | 0 | 10 | 6 | e08a9c2f2a |
| chlorophyll | no reference | 31 | 0 | 0 | 4 | 0 / 7 | 4 | 0 | 1 / 0 / 1 / ok (bands) | 0 of 46 | 0 | 39 | 16 | e6b22ab13a |
| coenzyme-a | no reference | 9 | 0 | 0 | 0 | 0 / 4 | 0 | 0 | 3 / 0 / 0 / ok (spine) | 0 of 31 | 0 | 9 | 8 | 0fb12c17c4 |
| ent-item6 | no reference | 8 | 0 | 0 | 0 | 0 / 0 | 2 | 0 | 2 / 0 / 0 / ok (bands) | 0 of 26 | 0 | 10 | 3 | e99bded111 |
| enterobactin | no reference | 8 | 0 | 0 | 1 | 0 / 0 | 2 | 0 | 6 / 0 / 1 / ok (bands) | 0 of 25 | 0 | 11 | 3 | 1608d8eca4 |
| furochromone | no reference | 8 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 4 / 0 / 0 / ok (spine) | 0 of 27 | 0 | 8 | 2 | bf7c865c4c |
| lipid-a | no reference | 7 | 0 | 0 | 1 | 0 / 2 | 1 | 0 | 22 / 1 / 0 / ok (bands) | 0 of 87 | 1 | 9 | 12 | 23c318875b |
| menaquinone | no reference | 11 | 0 | 0 | 1 | 0 / 2 | 1 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 32 | 2 | 13 | 3 | d33e6c1850 |
| sour-taste | no reference | 0 | 0 | 0 | 0 | 0 / 0 | 2 | 0 | 0 / 0 / 0 / ok (cell) | 0 of 14 | 4 | 2 | 5 | c72194de97 |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| invariants:duplicate_step | 4 | 0 | 0 |
| invariants:duplicate_step_main | 0 | 3 | 0 |
| invariants:near_duplicate_names | 0 | 2 | 0 |
| invariants:place_gap | 8 | 0 | 0 |
| invariants:place_label | 4 | 0 | 0 |
| invariants:shared_identifier | 4 | 2 | 0 |
| invariants:stoichiometry_not_stated | 0 | 9 | 0 |
| invariants:transport_same_place | 2 | 0 | 0 |
| invariants:transport_without_transporter | 0 | 7 | 0 |
| invariants:unbalanced_step | 0 | 0 | 17 |
| model_vs_drawing | 89 | 35 | 0 |

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
