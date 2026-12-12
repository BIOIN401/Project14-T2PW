# Kit comparison: A=oq60-kbase -> B=oq60-khead2

oq60-kbase: tree: C:/t/oq/int | sha: ddfcc8f8705eb550d9f17bf68ac65be401a41d98
oq60-khead2: tree: C:/t/oq/OQ-60 | sha: 94230a8861d3882d5be9889afc816c56894c6365

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 65 -> 65 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 17 -> 17 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 20 -> 20 | 20 -> 20 | 0 | 0 |

## artemisinin

Counts per check that moved: none

drawing.json moved (4): styles.auto.H: 924 -> 948; styles.bands.H: 752 -> 776; styles.cell.H: 924 -> 948; styles.spine.H: 760 -> 784


## biotin

Counts per check that moved: none

drawing.json moved (4): styles.auto.H: 816 -> 840; styles.bands.H: 816 -> 840; styles.cell.W: 1894 -> 1902; styles.spine.H: 568 -> 592


## urea_cycle

Counts per check that moved: none

drawing.json moved (8): styles.auto.crossings: 15 -> 9; styles.auto.duplicate_names: 20 -> 24; styles.bands.crossings: 15 -> 9; styles.bands.duplicate_names: 20 -> 24; styles.cell.W: 5124 -> 5159; styles.cell.duplicate_names: 20 -> 24; styles.spine.crossings: 37 -> 38; styles.spine.duplicate_names: 20 -> 24


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.82), urea_cycle_bands (x0.82), urea_cycle_cell (x0.75), urea_cycle_spine (x0.93)

sha256 of every checks.json, A then B:
- oq60-kbase artemisinin ab41ffd824255dd57e8bac25e58a9c1a51ddec5eb50374b12607bf9166a29af9
- oq60-khead2 artemisinin ab41ffd824255dd57e8bac25e58a9c1a51ddec5eb50374b12607bf9166a29af9
- oq60-kbase biotin ea636615cce2a4fa1aa0af3e66eac0584d604ee1007a5c70a7746539c307b6eb
- oq60-khead2 biotin ea636615cce2a4fa1aa0af3e66eac0584d604ee1007a5c70a7746539c307b6eb
- oq60-kbase irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq60-khead2 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq60-kbase urea_cycle 2541c0a1ba13e602c5e1c26e88bc0225676022cdbc7b7249e9a731310a5cf76c
- oq60-khead2 urea_cycle 2541c0a1ba13e602c5e1c26e88bc0225676022cdbc7b7249e9a731310a5cf76c
