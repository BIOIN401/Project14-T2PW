# Kit comparison: A=oq00c-a -> B=oq00c-b

oq00c-a: tree: C:/t/oq/OQ-00c | sha: 6422edbe8a74155431fe53dd6ad2f908187a8309
oq00c-b: tree: C:/t/oq/OQ-00c | sha: 6422edbe8a74155431fe53dd6ad2f908187a8309

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 65 -> 65 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 17 -> 17 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 23 -> 23 | 20 -> 20 | 0 | 0 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.82), urea_cycle_bands (x0.82), urea_cycle_cell (x0.76), urea_cycle_spine (x0.93)

sha256 of every checks.json, A then B:
- oq00c-a artemisinin 024c8a724ad8e9eef5f1bec4644c3c6be70487e3c3b5ab2065b9df8ac4784423
- oq00c-b artemisinin 024c8a724ad8e9eef5f1bec4644c3c6be70487e3c3b5ab2065b9df8ac4784423
- oq00c-a biotin 024d0841e6196228ac16a6968e236ccc49e1fc9601e81ca20355b8b3dc8ddf29
- oq00c-b biotin 024d0841e6196228ac16a6968e236ccc49e1fc9601e81ca20355b8b3dc8ddf29
- oq00c-a irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq00c-b irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq00c-a urea_cycle c2f58ded01398e760f04adfaf0f49dd2260947ac9390e88ec353fa768275c971
- oq00c-b urea_cycle c2f58ded01398e760f04adfaf0f49dd2260947ac9390e88ec353fa768275c971
