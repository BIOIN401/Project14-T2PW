# Test set baseline

No runs yet. This page holds the first full result of `tests/set/run_set.py`, so later changes can be
compared against it. Copy `runs/set-RESULTS.md` here after the first run, with the date, the commit and
the model.

What the old pipeline did on these pathways (from docs/output_quality/LEDGER.md and the Dec 14 reports),
for reference only, since it used a different scorer:

| key | input | old result |
|---|---|---|
| shikimate | PMID 38170905 | 7/7 steps (demo12) |
| caffeine | PMID 22293536 | passed (demo12) |
| spermidine | PMID 19603518 | passed; PathBank match 4/5 |
| aba | PMID 30463231 | passed; PathBank reactions 4/5 |
| catecholamine | PMID 31390824 | passed on Dec 12; Bedrock outage on Dec 14 |
| carotenoid | PMID 33530294 | PathBank match 13/41 |
| carnitine | by name | passed (demo12) |
| taurine, histamine, creatine, urea | by name | name runs often picked papers that only mention the pathway |
| heme | PMID 32121449 (demo13) | passed in demo13; PathBank reactions 10/21, core 8/8 on Dec 12 |
