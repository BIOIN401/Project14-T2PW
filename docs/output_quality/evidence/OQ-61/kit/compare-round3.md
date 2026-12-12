# Kit comparison: A=oq61-kbase3 -> B=oq61-khead3

oq61-kbase3: tree: C:/t/oq/OQ-61-base | sha: 7f51caea8070da38a732f1884c37c30f173298d6
oq61-khead3: tree: C:/t/oq/OQ-61 | sha: 1c5433c2db1a273bcd6d51a6db1b15f7f897e343

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 74 -> 74 | 1 -> 1 | 0 | 0 |
| biotin | byte-identical | 15 -> 15 | 13 -> 13 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 30 -> 30 | 12 -> 12 | 0 | 0 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.83), urea_cycle_bands (x0.83), urea_cycle_cell (x0.75), urea_cycle_spine (x0.94)

sha256 of every checks.json, A then B:
- oq61-kbase3 artemisinin d91d8b6689aabd0bf7976728b4f7330db83b81620ee2307f94cfef30198fa3c6
- oq61-khead3 artemisinin d91d8b6689aabd0bf7976728b4f7330db83b81620ee2307f94cfef30198fa3c6
- oq61-kbase3 biotin 24c4c02bda7b4485195a937ac232d5fe0267c613514164173501ce0c49828732
- oq61-khead3 biotin 24c4c02bda7b4485195a937ac232d5fe0267c613514164173501ce0c49828732
- oq61-kbase3 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq61-khead3 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq61-kbase3 urea_cycle cf08f12dfbe8b59437fb79149c12cd6ce68089d6642cb60aa2a8d0a15ffa4625
- oq61-khead3 urea_cycle cf08f12dfbe8b59437fb79149c12cd6ce68089d6642cb60aa2a8d0a15ffa4625
