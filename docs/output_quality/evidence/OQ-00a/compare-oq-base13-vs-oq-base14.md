# Kit comparison: A=oq-base13 -> B=oq-base14

oq-base13: tree: C:/t/oq/OQ-00a | sha: 72d82301c00603b78142c5693a8aee4dea4ad30e
oq-base14: tree: C:/t/oq/OQ-00a | sha: 72d82301c00603b78142c5693a8aee4dea4ad30e

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 57 -> 57 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 18 -> 18 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 19 -> 19 | 23 -> 23 | 0 | 0 |

## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.81), urea_cycle_bands (x0.87), urea_cycle_cell (x0.81)

sha256 of every checks.json, A then B:
- oq-base13 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base14 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base13 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base14 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base13 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base14 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base13 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
- oq-base14 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
