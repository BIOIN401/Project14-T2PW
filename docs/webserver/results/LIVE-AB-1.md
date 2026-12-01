# LIVE-AB-1: live A/B of the mapping changes VIS-18 + VIS-19 + VIS-22

Orchestrator record, 2026-12-01. Base `9c559e30` (before VIS-18) vs head `c8e21001` (all three merged). Run by a general-purpose sonnet agent (brief `C:/t/vis-runs/briefs/LIVE-AB-mapping.txt`); measurement only, no code changed. The agent report follows verbatim; working files in `C:/t/liveab/` (logs/, replay/).

**Verdict:** 0 right ids lost, 0 new wrong ids on 2 live papers (36 compounds). One wrong id corrected (alpha-KG 6344 Ketoprofen glucuronide -> 134 Oxoglutaric acid), three right ids gained (3-PHP 810, L-OPS/OPS 186). Small sample; consistent with the stored-corpus replays of VIS-18/19/22. Full-text came from the seeded cache (Europe PMC outage), so live fetch was not exercised.

---

# LIVE-AB: mapping VIS-18+19+22, base 9c559e30 vs head c8e21001

## What ran
- Head leg live (queue.sh, MINGB 6, wrapper bound 7200 s, batch timeout 5400 s), strict, one paper each, with the VIS-19 capture hook.
  - PMC7232280 (molybdenum cofactor): BW_EXIT 0, LIVE_EXIT 0, status pass, 86 min, `pathway.review_required.pwml` 55,776 bytes, 0 survivors.
  - PMC10031235 (L-serine): BW_EXIT 0, LIVE_EXIT 0, status pass, `pathway.review_required.pwml`, 0 survivors.
- Cache fix: the two good fulltext entries were copied into the head tree's `data/rag_index/acquire_cache/fulltext/`.
  `--fresh` only starts a new batch run dir and does not touch that cache. `verify_cache.py` read 51,253 / 74,000 chars before each leg.
  Acquisition funnel: no_full_text 0.
- Replay: the 3 captured map_payload calls per paper (db id source, shared DB memo, no network or LLM) on base and head,
  then fill + run_pwml_export of the last call. Queued, BW_EXIT 0.
- Worktrees (head, base) removed. Nothing committed; src/ and tests/ untouched.

## Results (per-compound ids, base -> head)
Moco (6 compounds): no id differences in any of the 3 calls.
Serine (30 compounds in call 2, 25 in call 3): 4 differences, all in call 2 (the raw Stage-2 input):
- alpha-KG: PB 6344 -> 134 (changed). 6344 is Ketoprofen glucuronide (HMDB0010334), WRONG. 134 is Oxoglutaric acid (C00026, CHEBI:30915). Verdict: fix. The full name "alpha-ketoglutarate" came from the paper pair.
- 3-PHP: none -> 810 Phosphohydroxypyruvic acid (C03232, CHEBI:30933, HMDB0001024). Verdict: GAIN, right (same KEGG as curated 287274).
- L-OPS: none -> 186 Phosphoserine (C01005, CHEBI:15811). Verdict: GAIN, right.
- OPS: none -> 186. Verdict: GAIN, right.
Removed: 0 ids. Right ids lost: 0. New wrong ids: 0.

## Limits of this measurement
- The call-3 input is the head run's own mapped payload, so base keeps those ids. The final PWMLs on base and head are
  byte-identical in both papers; they say nothing about the changes. The call-2 compound diff is the real signal.
- Only 2 papers and 36 compounds.

## Degraded sources
Europe PMC full text was not tested live (served from the seeded cache). No other source failure was logged by the legs.

## Logs and files
logs: C:/t/liveab/logs/{moco,serine,rep_moco,rep_serine}.log; reports C:/t/liveab/json; captures C:/t/liveab/dump;
legs C:/t/liveab/legs; replay C:/t/liveab/replay (*.diff.txt, memo_*.json); scripts C:/t/liveab/scripts.
No rule slip.
