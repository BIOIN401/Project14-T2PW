# Kit comparison: A=oq19-base2 -> B=oq19-tip2

oq19-base2: tree: C:/t/oq/OQ-19-proof | sha: 8d4bc9b7e00a6c1195542ee46ef0c2650ab63fa7
oq19-tip2: tree: C:/t/oq/OQ-19 | sha: 32c2a63bcba796ca3cf31e4da14de0bf4636d3bd

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 74 -> 74 | 1 -> 1 | 0 | 0 |
| biotin | byte-identical | 15 -> 15 | 13 -> 13 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 30 -> 30 | 12 -> 12 | 0 | 0 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.83), urea_cycle_bands (x0.83), urea_cycle_cell (x0.76), urea_cycle_spine (x0.94)

sha256 of every checks.json, A then B:
- oq19-base2 artemisinin c7afcd068e78a358e60cd1e6ca8029e3e4e16e6165bc15613ef19b587911edf9
- oq19-tip2 artemisinin c7afcd068e78a358e60cd1e6ca8029e3e4e16e6165bc15613ef19b587911edf9
- oq19-base2 biotin 24c4c02bda7b4485195a937ac232d5fe0267c613514164173501ce0c49828732
- oq19-tip2 biotin 24c4c02bda7b4485195a937ac232d5fe0267c613514164173501ce0c49828732
- oq19-base2 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq19-tip2 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq19-base2 urea_cycle cf08f12dfbe8b59437fb79149c12cd6ce68089d6642cb60aa2a8d0a15ffa4625
- oq19-tip2 urea_cycle cf08f12dfbe8b59437fb79149c12cd6ce68089d6642cb60aa2a8d0a15ffa4625
