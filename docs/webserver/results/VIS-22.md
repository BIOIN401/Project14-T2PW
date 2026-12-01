# VIS-22: follow-ups N1 and N2 from the VIS-19 round-2 review

Branch `vis/dup-row-guard`, from `webserver/refactor` c44e2cc6. Code `560df1bb`, `7b3eb92b`; tests `43e7614e`, `c0915ef2`.

## 1. What changed
- `compound_confirm.py`: `_row_ids` reads every id in a cell ("CHEBI:15414 67040" is two ids); new `has_database_id`, `shares_kegg_or_chebi`; `full_name_choice`'s duplicate test uses `_row_ids`.
- `map_ids.py` `_apply_full_name`: (N1) when the chosen row has no database id, widen the pool with the fuzzy rows and choose again; a row with ids replaces it only on a clear choice, else the id-less row stays. (N2) a chosen row sharing KEGG or ChEBI with the mapped row keeps the mapped row (decision `kept`).
- Tests: 4 new in `tests/test_vis19_full_name_match.py` (made-up ids 9900xx; the SAM fixture row 109175 now mirrors the live two-id cell).

## 2. Correction to VIS-19.md section 8 (N1 root cause)
Live row 109175 is not id-less: its ChEBI cell is "CHEBI:15414 67040" (see `evidence/VIS-22/logs/diag.log`). `_plain_id` turned that into one unknown id, so the F4 duplicate test (shares ChEBI 15414 with curated 921) never matched and 109175 won on "own name". The multi-id reader fixes it. The N1 widening handles truly id-less rows and is not hit live.

## 3. Proof
- Focused (VIS-19 + VIS-18 files): 70 passed, BW_EXIT 0, 0 survivors. Before the src fix the N1 and N2 tests fail.
- Live-DB probe, 28 sentences, `c44e2cc6` vs this head, both with paper text (`probe_compare.txt`): exactly one change, SAM 109175 -> 921 (right; KEGG C00019, ChEBI 15414). 0 right lost. Versus the original base (no paper text), SAM 14804 -> 921.
- VIS-19 replay, head only against the same base outputs and DB memo (copy; original memo sha256 unchanged): 8971 memo hits, 0 misses. `diff22.txt` is identical to VIS-19 round 1 `diff_r1.txt`: 104 files, 95 identical, 9 gains, 0 right lost. (The corpus SAM already reached 921 in round 1.)
- suite2 at `c0915ef2`: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1 skipped, web 85; BW_EXIT 0, 0 survivors.

## 4. Dead ends
First fixture design for N1 (a row with ids found only by fuzzy) failed until the row name differed by a trailing space; my first probe showed SAM unchanged, which led to the diagnosis in section 2.

## Open questions
None new. N3 (class terms get class rows) stays with the PO.

## 5. Review round 1 fixes (verdict CHANGES_REQUESTED; code `031ac0f7`, final head `ab3999ba`)
Review: `C:/t/rev-vis22-out/REVIEW.md`.
- **F1 [blocking] N2 dropped.** The rule "keep the base row when the chosen row shares KEGG/ChEBI" is removed with its test and fixture rows (`shares_kegg_or_chebi` deleted). In live PathBank 326 pairs of different compounds share an id (Stigmastanol and Water share ChEBI 15377; Coutaric acid "CA" and Hydrochloric acid share KEGG C01327), and N2 never fired in the probe or the replay. Sections 1 and 3 above describe N2; this section holds. The multi-id cell reader (the SAM root cause) and the N1 widening stay.
- **F2.** The cell reader keeps only tokens that contain a digit, so "CHEBI 15414" (no colon) cannot give a bogus "chebi" token. Test: `test_vis22_a_cell_with_two_ids_counts_both` covers both cells.
- **F3 [known limit].** The N1 widening ranks database ids above "own name", so a fuzzy row confirmed only by a PathBank synonym can replace an id-less exact-name row; `has_database_id` also counts junk KEGG cells (10 live, e.g. "40", "K01628"); it adds one `map_compound` call. Not hit live; a tie leaves the id-less row.
- **F5.** `evidence/VIS-22/diff_r1_vis19.txt` is VIS-19 round 1's `diff_r1.txt` (sha256 prefix eeb347254931241b); `diff22.txt` equals it (checked with diff: identical).
- **Re-run at `ab3999ba`:** focused 69 passed (BW_EXIT 0, 0 survivors). Probe 28 sentences vs `c44e2cc6`: exactly one change, SAM 109175 -> 921; 0 right lost. Replay (memo copy, 8971 hits, 0 misses): identical to VIS-19 round 1, 0 right lost. suite2: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1 skipped, web 85; BW_EXIT 0, 0 survivors (`logs/suite3.log`).


## Review verdict and merge (orchestrator, 2026-12-01)

- **Review round 1** (ws-reviewer opus/high, head `b30bb3c2`): CHANGES_REQUESTED.
  - F1 (blocking): N2 assumed rows that share a KEGG or ChEBI id are the same compound. A census of live PathBank found 326 counter-examples, e.g. Stigmastanol and Water share ChEBI 15377, and Coutaric acid "CA" and Hydrochloric acid share KEGG C01327. N2 fired 0 times in the probe and the replay.
  - Notes F2-F5.
  - Review copy: `C:/t/rev-vis22-out/REVIEW.md`.
- **Round 1 fixes** (sonnet implementer):
  - N2 dropped.
  - The cell reader now keeps only tokens that contain a digit.
  - Committed `diff_r1_vis19.txt`.
- **Review round 2** (same reviewer, head `71899551`, code `ab3999ba`): **APPROVE WITH NOTES**.
  - The census re-run on all 276,783 live rows shows no row read differently.
  - The probe changes exactly one id: SAM 109175 -> 921.
  - Notes: the sha256 quoted in section 5 is the CRLF copy's (the committed file is `c77394a7...`); sections 1 and 3 still describe N2; there are two slightly different "has ids" checks, which disagree on no live cell.
  - Review copy: `C:/t/rev-vis22-out/REVIEW-r2.md`.
- **Merged** as `c8e21001` (`--no-ff` of `71899551` onto `c44e2cc6`). The merge code equals the tested tree `ab3999ba`, so suite2 stands: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1, web 85, BW_EXIT 0, 0 survivors.
- **Server redeployed:** `deploy/local` `944a4147`, pages 200.
- **Combined live A/B dispatched:** VIS-18+19+22, base `9c559e30` vs head `c8e21001`, run by a general-purpose sonnet agent (brief `C:/t/vis-runs/briefs/LIVE-AB-mapping.txt`).
