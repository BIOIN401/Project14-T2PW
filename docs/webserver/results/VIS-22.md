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
