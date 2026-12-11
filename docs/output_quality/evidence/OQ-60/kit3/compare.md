# Kit comparison: A=oq60-kbase2 -> B=oq60-khead3

oq60-kbase2: tree: C:/t/oq/int | sha: 8d4bc9b7e00a6c1195542ee46ef0c2650ab63fa7
oq60-khead3: tree: C:/t/oq/OQ-60 | sha: 83b9cfda6846ce9d0f2d2db9c81a1a4d83668a15

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 74 -> 74 | 1 -> 1 | 0 | 0 |
| biotin | byte-identical | 15 -> 15 | 13 -> 13 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 30 -> 30 | 12 -> 12 | 0 | 0 |

## artemisinin

Counts per check that moved: none

drawing.json moved (6): styles.auto.H: 924 -> 776; styles.auto.W: 2434 -> 2180; styles.auto.style_drawn: cell -> bands; styles.bands.H: 752 -> 776; styles.cell.H: 924 -> 948; styles.spine.H: 760 -> 784


## biotin

Counts per check that moved: none

drawing.json moved (5): styles.auto.H: 816 -> 840; styles.bands.H: 816 -> 840; styles.cell.H: 944 -> 968; styles.cell.W: 1795 -> 1803; styles.spine.H: 568 -> 592


## urea_cycle

Counts per check that moved: none

drawing.json moved (6): styles.auto.duplicate_names: 20 -> 24; styles.bands.duplicate_names: 20 -> 24; styles.cell.W: 5108 -> 5143; styles.cell.duplicate_names: 20 -> 24; styles.spine.crossings: 40 -> 38; styles.spine.duplicate_names: 20 -> 24


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.83), urea_cycle_bands (x0.83), urea_cycle_cell (x0.76), urea_cycle_spine (x0.94)

sha256 of every checks.json, A then B:
- oq60-kbase2 artemisinin c7afcd068e78a358e60cd1e6ca8029e3e4e16e6165bc15613ef19b587911edf9
- oq60-khead3 artemisinin d91d8b6689aabd0bf7976728b4f7330db83b81620ee2307f94cfef30198fa3c6
- oq60-kbase2 biotin 24c4c02bda7b4485195a937ac232d5fe0267c613514164173501ce0c49828732
- oq60-khead3 biotin 24c4c02bda7b4485195a937ac232d5fe0267c613514164173501ce0c49828732
- oq60-kbase2 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq60-khead3 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq60-kbase2 urea_cycle cf08f12dfbe8b59437fb79149c12cd6ce68089d6642cb60aa2a8d0a15ffa4625
- oq60-khead3 urea_cycle cf08f12dfbe8b59437fb79149c12cd6ce68089d6642cb60aa2a8d0a15ffa4625
