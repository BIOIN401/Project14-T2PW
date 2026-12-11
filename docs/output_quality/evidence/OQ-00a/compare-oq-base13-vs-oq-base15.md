# Kit comparison: A=oq-base13 -> B=oq-base15

oq-base13: tree: C:/t/oq/OQ-00a | sha: 72d82301c00603b78142c5693a8aee4dea4ad30e
oq-base15: tree: C:/t/oq/OQ-00a | sha: 5d3f1801a5e0f3f1d60baf9f5bf516c0eb6531eb

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 57 -> 57 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 18 -> 18 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 19 -> 19 | 23 -> 23 | 0 | 0 |

## artemisinin

Counts per check that moved: none

score.json moved (4): completion.counts.partial: 0 -> 1; completion.counts.wrong: 1 -> 0; provisional: None -> scored against an unreviewed reference (OQ-00b); totals.wrongly_added: 1 -> 0


## biotin

Counts per check that moved: none

score.json moved (1): provisional: None -> scored against an unreviewed reference (OQ-00b)


## irinotecan

Counts per check that moved: none

score.json moved (1): provisional: None -> scored against an unreviewed reference (OQ-00b)


## urea_cycle

Counts per check that moved: none

score.json moved (6): completion.counts.equals: 3 -> 4; completion.counts.incomplete: 6 -> 4; completion.counts.partial: 4 -> 5; provisional: None -> scored against an unreviewed reference (OQ-00b); totals.completion_ok: 3 -> 4; totals.wrongly_added: 4 -> 3


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.81), urea_cycle_bands (x0.87), urea_cycle_cell (x0.81)

sha256 of every checks.json, A then B:
- oq-base13 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base15 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base13 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base15 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base13 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base15 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base13 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
- oq-base15 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
