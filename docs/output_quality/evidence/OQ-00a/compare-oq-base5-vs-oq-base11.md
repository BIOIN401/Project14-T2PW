# Kit comparison: A=oq-base5 -> B=oq-base11

oq-base5: tree: C:/t/oq/OQ-00a | sha: 12155915fe006682ae4556e103cce2beb8643ed6
oq-base11: tree: C:/t/oq/OQ-00a | sha: 99d40a9f32b0158d8ac4e7d3f4e4ff7482770032

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | byte-identical | 57 -> 57 | 8 -> 8 | 0 | 0 |
| biotin | byte-identical | 9 -> 9 | 18 -> 18 | 0 | 0 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | differs | 19 -> 19 | 20 -> 23 | 0 | 3 |

## artemisinin

Counts per check that moved: none

score.json moved (28): available: False -> True; completion.counts.equals: None -> 2; completion.counts.incomplete: None -> 7; completion.counts.missing: None -> 0; completion.counts.not_anchored: None -> 0; completion.counts.partial: None -> 0; completion.counts.wrong: None -> 2; skipped: no reference file -> None; stated.enzymes.found: None -> 9; stated.enzymes.recall_pct: None -> 75.0; stated.enzymes.total: None -> 12; stated.participants.found: None -> 10; stated.participants.recall_pct: None -> 100.0; stated.participants.total: None -> 10; stated.places.found: None -> 1; stated.places.recall_pct: None -> 33.3; stated.places.total: None -> 3; stated.regulation.found: None -> 0; stated.regulation.total: None -> 0; stated.transporters.found: None -> 0; stated.transporters.total: None -> 0; totals.completion_ok: None -> 2; totals.completion_steps: None -> 11; totals.must_not_hits: None -> 0; totals.reference_problems: None -> 0; totals.stated_recall_pct: None -> 80.0; totals.stated_wrong: None -> 0; totals.wrongly_added: None -> 2


## biotin

Counts per check that moved: none

score.json moved (30): available: False -> True; completion.counts.equals: None -> 2; completion.counts.incomplete: None -> 5; completion.counts.missing: None -> 0; completion.counts.not_anchored: None -> 0; completion.counts.partial: None -> 0; completion.counts.wrong: None -> 0; skipped: no reference file -> None; stated.enzymes.found: None -> 5; stated.enzymes.recall_pct: None -> 100.0; stated.enzymes.total: None -> 5; stated.participants.found: None -> 7; stated.participants.recall_pct: None -> 100.0; stated.participants.total: None -> 7; stated.places.found: None -> 3; stated.places.recall_pct: None -> 100.0; stated.places.total: None -> 3; stated.regulation.found: None -> 0; stated.regulation.recall_pct: None -> 0.0; stated.regulation.total: None -> 2; stated.transporters.found: None -> 0; stated.transporters.recall_pct: None -> 0.0; stated.transporters.total: None -> 1; totals.completion_ok: None -> 2; totals.completion_steps: None -> 7; totals.must_not_hits: None -> 1; totals.reference_problems: None -> 0; totals.stated_recall_pct: None -> 83.3; totals.stated_wrong: None -> 0; totals.wrongly_added: None -> 0


## irinotecan

Counts per check that moved: none

score.json moved (29): available: False -> True; completion.counts.equals: None -> 1; completion.counts.incomplete: None -> 6; completion.counts.missing: None -> 2; completion.counts.not_anchored: None -> 0; completion.counts.partial: None -> 0; completion.counts.wrong: None -> 0; skipped: no reference file -> None; stated.enzymes.found: None -> 7; stated.enzymes.recall_pct: None -> 87.5; stated.enzymes.total: None -> 8; stated.participants.found: None -> 6; stated.participants.recall_pct: None -> 100.0; stated.participants.total: None -> 6; stated.places.found: None -> 6; stated.places.recall_pct: None -> 100.0; stated.places.total: None -> 6; stated.regulation.found: None -> 2; stated.regulation.recall_pct: None -> 50.0; stated.regulation.total: None -> 4; stated.transporters.found: None -> 0; stated.transporters.total: None -> 0; totals.completion_ok: None -> 1; totals.completion_steps: None -> 9; totals.must_not_hits: None -> 0; totals.reference_problems: None -> 4; totals.stated_recall_pct: None -> 87.5; totals.stated_wrong: None -> 6; totals.wrongly_added: None -> 0


## urea_cycle

Counts per check that moved: invariants:duplicate_step_main warning 2 -> 5

Only in B (new) (3):
- [warning] invariants:duplicate_step_main: reactions: #1 'CPS1 reaction', #7 'CPS1 reaction', #11 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix 
- [warning] invariants:duplicate_step_main: reactions: #2 'OTC reaction', #8 'OTC reaction', #12 'OTC reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix / m
- [warning] invariants:duplicate_step_main: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction', #15 'ARG1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (h

score.json moved (29): available: False -> True; completion.counts.equals: None -> 2; completion.counts.incomplete: None -> 2; completion.counts.missing: None -> 0; completion.counts.not_anchored: None -> 0; completion.counts.partial: None -> 3; completion.counts.wrong: None -> 0; skipped: no reference file -> None; stated.enzymes.found: None -> 6; stated.enzymes.recall_pct: None -> 100.0; stated.enzymes.total: None -> 6; stated.participants.found: None -> 13; stated.participants.recall_pct: None -> 100.0; stated.participants.total: None -> 13; stated.places.found: None -> 6; stated.places.recall_pct: None -> 100.0; stated.places.total: None -> 6; stated.regulation.found: None -> 1; stated.regulation.recall_pct: None -> 5.0; stated.regulation.total: None -> 20; stated.transporters.found: None -> 0; stated.transporters.total: None -> 0; totals.completion_ok: None -> 2; totals.completion_steps: None -> 7; totals.must_not_hits: None -> 0; totals.reference_problems: None -> 1; totals.stated_recall_pct: None -> 57.8; totals.stated_wrong: None -> 19; totals.wrongly_added: None -> 10


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.81), urea_cycle_bands (x0.87), urea_cycle_cell (x0.81)

sha256 of every checks.json, A then B:
- oq-base5 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base11 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq-base5 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base11 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq-base5 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base11 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq-base5 urea_cycle cb5c7194a230c5e05085fc9392725894e7f84d0fa42889a9cecc3ce2a3eb665d
- oq-base11 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
