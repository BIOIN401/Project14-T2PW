# Output Quality check kit: oq50-base9

    tree: C:/t/oq/OQ-50-base
    sha: 4e3f98dbdea7a543ec6a04d548ce93d49849fe95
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
| ceramide-sphingolipid | no reference | 7 | 16 (8 molecules) | 2 | 1 | 0 / 2 | 4 | 0 | 2 / 3 / 0 / ok (bands) | 0 of 37 | 0 | 30 | 6 | 519146e7de |
| chlorophyll | no reference | 31 | 35 (34 molecules) | 0 | 4 | 0 / 7 | 4 | 0 | 1 / 0 / 0 / ok (bands) | 0 of 46 | 0 | 74 | 16 | 7cfe90b13f |
| coenzyme-a | no reference | 9 | 2 (2 molecules) | 0 | 0 | 0 / 4 | 0 | 0 | 3 / 0 / 0 / ok (spine) | 0 of 31 | 0 | 11 | 8 | 5ed2fbcd28 |
| ent-item6 | no reference | 8 | 3 (3 molecules) | 1 | 0 | 0 / 0 | 2 | 0 | 6 / 0 / 0 / ok (bands) | 0 of 26 | 0 | 14 | 3 | 691e04d9f7 |
| enterobactin | no reference | 8 | 4 (4 molecules) | 1 | 1 | 0 / 0 | 2 | 0 | 9 / 0 / 0 / ok (bands) | 0 of 25 | 0 | 16 | 3 | 0ccba0c05a |
| furochromone | no reference | 8 | 59 (20 molecules) | 1 | 0 | 0 / 0 | 0 | 0 | 5 / 0 / 0 / ok (bands) | 0 of 27 | 0 | 68 | 2 | 0af50d43ca |
| lipid-a | no reference | 7 | 14 (9 molecules) | 1 | 1 | 0 / 2 | 1 | 0 | 14 / 1 / 0 / ok (bands) | 0 of 87 | 1 | 24 | 12 | 6204657d0f |
| menaquinone | no reference | 11 | 1 (1 molecules) | 2 | 1 | 0 / 2 | 1 | 0 | 0 / 1 / 0 / ok (bands) | 0 of 32 | 2 | 16 | 3 | 3fa6b6bd4e |
| sour-taste | no reference | 0 | 0 | 0 | 0 | 0 / 0 | 2 | 0 | 0 / 0 / 0 / ok (bands) | 0 of 14 | 4 | 2 | 5 | 2d00074684 |

## Findings by check (pathways that ran)

| check | error | warning | info |
|---|---|---|---|
| drawing_vs_sbml | 134 | 0 | 0 |
| invariants:duplicate_step | 4 | 0 | 0 |
| invariants:duplicate_step_main | 0 | 3 | 0 |
| invariants:near_duplicate_names | 0 | 2 | 0 |
| invariants:place_gap | 10 | 0 | 0 |
| invariants:place_label | 4 | 0 | 0 |
| invariants:sbml_layout | 0 | 0 | 8 |
| invariants:shared_identifier | 4 | 2 | 0 |
| invariants:stoichiometry_not_stated | 0 | 9 | 0 |
| invariants:transport_same_place | 2 | 0 | 0 |
| invariants:transport_without_transporter | 0 | 7 | 0 |
| invariants:unbalanced_step | 0 | 0 | 17 |
| model_vs_drawing | 89 | 35 | 0 |
| names | 8 | 0 | 0 |

Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.
