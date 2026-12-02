# VIS-23: stop caching failed full-text downloads

PO ruling 2026-12-01: "we shouldnt cache failed downloads".
Code commit: ee836eab on `vis/no-empty-fetch-cache` (from webserver/refactor 5a70c631).

## Change (src/t2pw/rag/acquire.py, `fetch_full_text` only)
1. An empty or whitespace-only text is never written to `acquire_cache/fulltext/`.
2. On read, a cached entry whose `full_text` is empty or whitespace is a MISS, so the fetch runs again. Poisoned files on disk are not deleted; they are overwritten on the next successful fetch.
3. `map_ids._europepmc_full_text` is unchanged (no cache of its own).

## Other caches on this path (checked)
- `AcquireCache` (generic, one file per key): only `fetch_full_text` stores a failure in it. Search results are cached by query hash elsewhere and are not touched here.
- PMID/DOI to PMCID resolution (`_resolve_europepmc_item`): not cached at all; each call re-queries. No negative cache.
- `_europepmc_full_text`: no cache, no memo. Returns "" on failure.
- `data/id_mapping_cache.json` / `MappingCache`: not used by the full-text path.
So `fetch_full_text` was the single sticky-failure point.

## Cost
A genuinely closed-access paper (no PMC full text) is now re-requested on every run: one extra Europe PMC request (two when a PMID/DOI must first be resolved) per such paper per run. No TTL or negative cache added (not trivially small, and the PO ruled against caching failures).

## No-regression
A non-empty cache entry takes the same branch as before and returns `str(cached["full_text"])`, the identical string as the old `str(cached.get("full_text") or "")`, so those hits are byte-identical. Output can change only for papers whose cached text was empty (or whitespace), which now get a fresh fetch. A whitespace-only text that previously was cached and returned is now refetched; its returned value on a failed refetch is unchanged.

## Tests (tests/test_vis23_no_failed_fulltext_cache.py, no network)
failed fetch writes no file (empty, exception, whitespace); empty entry ignored and refetched; non-empty entry served with zero fetches; successful fetch cached.

## Gates
- Focused (VIS-23 + test_rag_acquire + test_batch_fetch + test_rag_admission_production_path): 58 passed, BW_EXIT=0, survivors 0. Evidence: evidence/VIS-23/focused.log.
- suite2 on clean tree at ee836eab: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370 passed + 1 skipped, web 85; BW_EXIT=0, survivors 0. Evidence: evidence/VIS-23/suite2.log.

## Failed / dead ends
First focused run included tests/test_c055_rag_loop_wiring.py (AppTest file): it stalled to the 900 s wrapper timeout (BW_EXIT=124), the known AppTest-stall failure mode, not a regression. It was dropped from the focused set; it is not in suite2 either. It was not re-run.

## Open questions
None blocking. Optional: if repeated re-requests of closed-access papers become a rate-limit concern on the public server, a short-TTL negative cache (e.g. 1 hour) would bound it. Cost: ~15 lines and a clock-dependent test; benefit: fewer requests. Not done.


## Review verdict and merge (orchestrator, 2026-12-01)

- **Review** (ws-reviewer opus/high, head `b6664a7e`, code `ee836eab`): **APPROVE WITH NOTES**, nothing blocking. The reviewer has no write access, so its verdict is recorded here.
  - F1: correct. Also, `refresh=True` with a failed fetch no longer overwrites a good entry with "".
  - F2 (follow-up, pre-existing): any non-empty HTTP 200 body (a maintenance page, or an XML shell with only title and abstract) is still cached. Accepting text only when the XML has a `<body>` needs its own no-regression check.
  - F3: during an outage each uncached paper costs up to 6 requests and about 90 s per run. Add a per-job memo or a short-TTL negative cache before the public server.
  - F4: the cache write is not atomic, but it repairs itself. Temp file plus `os.replace` would be cleaner (pre-existing).
  - F5 (follow-up): comments in `service/driver_bridge.py:178` and `service/inputs.py:210-213` still say empty downloads are cached; the W1 Q3 `use_cache=False` workaround can be revisited.
  - F6: 2 of the 4 tests fail on base (the other 2 guard the hit and write paths by design).
  - F7: gates confirmed.
  - F8: the reviewer's worktrees `C:/t/rev-vis23-out/base` and `head` need removal by the PO.
- **Merged** as `0b1be0ba` (`--no-ff` of `b6664a7e` onto `8a67305a`). The merge code equals the tested tree `ee836eab`, so suite2 stands: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1, web 85, BW_EXIT 0, 0 survivors.
- **Server redeployed:** `deploy/local` `d89b2a18`.
