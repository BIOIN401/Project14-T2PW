# Test set baseline

Results of `tests/set/run_set.py` against PathBank gold. The scorer, the gold and the set changed between
these runs, so compare only runs scored the same way.

| result | date | code | model | set | found | extras | rows passing | table |
|---|---|---|---|---|---|---|---|---|
| first | 2026-12-18 | `8984dba4` (job 13) | `google/gemma-4-31b-it` | 12 rows | 35/139 | not recorded | 5 of 12 | `docs/output_quality/evidence/2026-12-18/live-checks/SCORES.md` |
| final55 | 2026-12-21 | `ce01af6b` | `google/gemma-4-31b-it` | 32 rows | 205/289 | 240 | 28 of 32 | `docs/output_quality/evidence/2026-12-21/SCORE_FINAL55.md` |
| job 58 baseline | 2026-12-22 | `1134335a` | google/gemma-4-31b-it | 32 rows | 204/289 | 217 | 27/32 | `docs/output_quality/evidence/2026-12-21/fast/m58_set32.txt` |

Rows of final55 that do not pass: folate, omega3, phaseic, pterin.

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
