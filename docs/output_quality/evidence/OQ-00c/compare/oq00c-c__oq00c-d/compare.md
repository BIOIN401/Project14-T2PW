# Kit comparison: A=oq00c-c -> B=oq00c-d

oq00c-c: tree: C:/t/oq/OQ-00c | sha: b38ab64f65ee5a965d7af28cfdd1acfb0b5c7b90
oq00c-d: tree: C:/t/oq/OQ-00c | sha: 1b85239a3f1d83aad2d60b9da749930c5d1bdc35

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 65 -> 65 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 17 -> 17 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 23 -> 23 | 20 -> 20 | 0 | 0 |

## artemisinin

Counts per check that moved: none

score.json moved (1): reference_source.git_head: b38ab64f65ee5a965d7af28cfdd1acfb0b5c7b90 -> 1b85239a3f1d83aad2d60b9da749930c5d1bdc35


## biotin

Counts per check that moved: none

score.json moved (1): reference_source.git_head: b38ab64f65ee5a965d7af28cfdd1acfb0b5c7b90 -> 1b85239a3f1d83aad2d60b9da749930c5d1bdc35


## irinotecan

Counts per check that moved: none

score.json moved (1): reference_source.git_head: b38ab64f65ee5a965d7af28cfdd1acfb0b5c7b90 -> 1b85239a3f1d83aad2d60b9da749930c5d1bdc35


## urea_cycle

Counts per check that moved: none

score.json moved (1): reference_source.git_head: b38ab64f65ee5a965d7af28cfdd1acfb0b5c7b90 -> 1b85239a3f1d83aad2d60b9da749930c5d1bdc35


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.82), urea_cycle_bands (x0.82), urea_cycle_cell (x0.76), urea_cycle_spine (x0.93)

sha256 of every checks.json, A then B:
- oq00c-c artemisinin 024c8a724ad8e9eef5f1bec4644c3c6be70487e3c3b5ab2065b9df8ac4784423
- oq00c-d artemisinin 024c8a724ad8e9eef5f1bec4644c3c6be70487e3c3b5ab2065b9df8ac4784423
- oq00c-c biotin 024d0841e6196228ac16a6968e236ccc49e1fc9601e81ca20355b8b3dc8ddf29
- oq00c-d biotin 024d0841e6196228ac16a6968e236ccc49e1fc9601e81ca20355b8b3dc8ddf29
- oq00c-c irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq00c-d irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq00c-c urea_cycle c2f58ded01398e760f04adfaf0f49dd2260947ac9390e88ec353fa768275c971
- oq00c-d urea_cycle c2f58ded01398e760f04adfaf0f49dd2260947ac9390e88ec353fa768275c971
