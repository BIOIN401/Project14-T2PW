# 32-row scored run after jobs 49a, 51, 52, 53, 54, 55 (final55)

Code: `ce01af6b` (job 50 not merged). Run 2026-12-21 16:15-16:43, `SLIM_HTTP_INTERVAL=1.0`, beside the 36-pathway
and plant reruns. Wrapper report `C:/t/vis-runs/final55/wrapper.json`, 0 survivors.

| run | code | found | extras | passing |
|---|---|---|---|---|
| final48 | `ece762e8` | 204/289 | 238 | 28 |
| final55 | `ce01af6b` | 205/289 | 240 | 28 |

Changed rows (all others identical in found, extras and pass):

| row | found | extras | pass |
|---|---|---|---|
| choline | 6/6 -> 6/6 | 9 -> 8 | yes |
| pterin | 2/8 -> 3/8 | 7 -> 10 | no |

Lines in `slim/t2pw_slim` since final48: +268 / -250 (net +18). Tests: +141 / -4.

| job | added | removed |
|---|---|---|
| 49a (keep possible-only runs, dead-LLM stop) | 12 | 8 |
| 51 (KEGG comma, OpenAlex give-up, request interval) | 40 | 9 |
| 52 (no-main-side rule; join and fold tried and dropped) | 69 | 57 |
| 53 (drawing: cap notice, dashed transports, legend) | 121 | 42 |
| 54 cleanup (four unused lookups) | 0 | 66 |
| 55 cleanup (one make_solid, own-map branch, four unused names) | 118 | 160 |

Per-commit sums (360 / 342) exceed the total diff because the repairs rewrote lines added earlier in the same job.
Cleanup so far (54 + 55): net -108 lines. Fixes (49a, 51, 52, 53): net +126 lines.
Not done: D (kegg_hold.py kept; analysis B shows the general arrow check leaves R02287 backwards), F and G (wait for
the 36-pathway and plant reruns).

Pterin, by hand: the new filled steps are the folate branch (dihydroneopterin triphosphate to dihydropteroate, and
4-aminobenzoate from aminodeoxychorismate). They are real biology but most are outside this gold. One new filled step
runs backwards: dihydroxanthopterin + glycolaldehyde + formate to dihydroneopterin + O2 (the oxygenase runs the other
way). Logged for the comparison round, no fix yet.
