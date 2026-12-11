# Kit comparison: A=oq-base -> B=oq-base2

oq-base: tree: C:/t/oq/OQ-00a | sha: 2ab0f09a24086f44aed56ac2b9c0354135afc8bb
oq-base2: tree: C:/t/oq/OQ-00a | sha: 2ab0f09a24086f44aed56ac2b9c0354135afc8bb

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 58 -> 58 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 18 -> 18 | 0 | 0 |
| irinotecan | byte-identical | 41 -> 41 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 21 -> 21 | 22 -> 22 | 0 | 0 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.81), urea_cycle_bands (x0.87), urea_cycle_cell (x0.81)

sha256 of every checks.json, A then B:
- oq-base artemisinin 44aa077bcac0218e1564583ee04bee276f2d3c508ba9dd9ae746bd03cb44b414
- oq-base2 artemisinin 44aa077bcac0218e1564583ee04bee276f2d3c508ba9dd9ae746bd03cb44b414
- oq-base biotin 02ed27fe1a47125430fb9e8a15618db09222f2aa8d312d5f74c0fa34c8361b9a
- oq-base2 biotin 02ed27fe1a47125430fb9e8a15618db09222f2aa8d312d5f74c0fa34c8361b9a
- oq-base irinotecan d57fbbeda29f34abc8f88515855682e041bd9acadee23f2190902e43a19110e4
- oq-base2 irinotecan d57fbbeda29f34abc8f88515855682e041bd9acadee23f2190902e43a19110e4
- oq-base urea_cycle ce97c05b9a841352ec7af4a6f8c5764b324e62abfeaf5730a8a93416d060ab1b
- oq-base2 urea_cycle ce97c05b9a841352ec7af4a6f8c5764b324e62abfeaf5730a8a93416d060ab1b
