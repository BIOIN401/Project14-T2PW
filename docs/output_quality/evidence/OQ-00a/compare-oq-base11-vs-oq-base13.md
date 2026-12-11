# Kit comparison: A=oq-base11 -> B=oq-base13

oq-base11: tree: C:/t/oq/OQ-00a | sha: 99d40a9f32b0158d8ac4e7d3f4e4ff7482770032
oq-base13: tree: C:/t/oq/OQ-00a | sha: 72d82301c00603b78142c5693a8aee4dea4ad30e

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 57 -> 57 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 18 -> 18 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | byte-identical | 19 -> 19 | 23 -> 23 | 0 | 0 |

## artemisinin

Counts per check that moved: none

score.json moved (10): completion.counts.missing: 0 -> 1; completion.counts.reference_problem: None -> 0; completion.counts.wrong: 2 -> 1; reference_source.folder: None -> C:/t/vis-runs/scratch/oq/OQ-00a/reftree; reference_source.sha256: None -> fd3f5a1ece8a9b4266b60353de067097846dfcd6f75eea9c6795f11cdea4cd6f; stated.places.found: 1 -> 0; stated.places.recall_pct: 33.3 -> 0.0; totals.stated_recall_pct: 80.0 -> 76.0; totals.stated_wrong: 0 -> 1; totals.wrongly_added: 2 -> 1


## biotin

Counts per check that moved: none

score.json moved (10): completion.counts.equals: 2 -> 1; completion.counts.missing: 0 -> 1; completion.counts.reference_problem: None -> 0; reference_source.folder: None -> C:/t/vis-runs/scratch/oq/OQ-00a/reftree; reference_source.sha256: None -> 14601668a66efa5261ba4769c22ffca9594ba6cfffe1f321ffd7042582c2150f; stated.places.recall_pct: 100.0 -> 75.0; stated.places.total: 3 -> 4; totals.completion_ok: 2 -> 1; totals.stated_recall_pct: 83.3 -> 78.9; totals.stated_wrong: 0 -> 1


## irinotecan

Counts per check that moved: none

score.json moved (12): completion.counts.missing: 2 -> 0; completion.counts.reference_problem: None -> 2; reference_source.folder: None -> C:/t/vis-runs/scratch/oq/OQ-00a/reftree; reference_source.sha256: None -> 14e3889c42f72df26a421472b8f7f577cca3d6e2da83f05de3010963daa683df; stated.places.found: 6 -> 3; stated.places.recall_pct: 100.0 -> 42.9; stated.places.total: 6 -> 7; stated.regulation.found: 2 -> 4; stated.regulation.recall_pct: 50.0 -> 100.0; totals.completion_steps: 9 -> 7; totals.stated_recall_pct: 87.5 -> 80.0; totals.stated_wrong: 6 -> 2


## urea_cycle

Counts per check that moved: none

score.json moved (22): completion.counts.equals: 2 -> 3; completion.counts.incomplete: 2 -> 6; completion.counts.missing: 0 -> 1; completion.counts.partial: 3 -> 4; completion.counts.reference_problem: None -> 0; completion.counts.wrong: 0 -> 1; reference_source.folder: None -> C:/t/vis-runs/scratch/oq/OQ-00a/reftree; reference_source.sha256: None -> e429313b59b61ec63654f06fbdabdfb517cfec80fcd22fe369daa4c72fc8d1aa; stated.enzymes.found: 6 -> 11; stated.enzymes.recall_pct: 100.0 -> 84.6; stated.enzymes.total: 6 -> 13; stated.participants.found: 13 -> 21; stated.participants.recall_pct: 100.0 -> 91.3; stated.participants.total: 13 -> 23; stated.places.recall_pct: 100.0 -> 35.3; stated.places.total: 6 -> 17; totals.completion_ok: 2 -> 3; totals.completion_steps: 7 -> 15; totals.reference_problems: 1 -> 5; totals.stated_recall_pct: 57.8 -> 53.4; totals.stated_wrong: 19 -> 4; totals.wrongly_added: 10 -> 4


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.81), urea_cycle_bands (x0.87), urea_cycle_cell (x0.81)

sha256 of every checks.json, A then B:
- oq-base11 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base13 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base11 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base13 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base11 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base13 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base11 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
- oq-base13 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
