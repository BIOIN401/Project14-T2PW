VERDICT: APPROVE
Reviewed: oq/OQ-11-name-index 47805d53..96e90925 (fix round: code 718beb81, docs 96e90925; branch base ab1d9130)

Findings (most severe first):

  [nit] src/t2pw/pwml/name_index.py:36-46 (pre-existing, unchanged since ab1d9130, not in the delta): `_hmdb_variants` assumes the value already starts with "HMDB" and strips 4 characters without checking. The new `normalize_index_id` (:49-54) copies that assumption, but only for the report's `id_value`. The guard (`_record_carries`) compares the derived variant, not the identifier the row carried, so it cannot catch a wrong variant.
    Failure scenario: a row with `hmdb_id: "12345"` (no prefix) is looked up as "12345", "HMDB0000005" and "HMDB5". If the index holds HMDB0000005 for a record that carries HMDB0000005, the guard accepts it and the row is renamed to compound HMDB0000005's name. Not reachable on today's data: all 181 hmdb values in the study legs' `final_mapped.json` files are prefixed. Fix if wanted: return [] (or only `text`) when `text` does not start with "HMDB". Not a reason to hold this task.

Checked and found sound:
- Fix-round diff (`git diff 47805d53..96e90925 -- src tests`): it touches only name_index.py, compound_resolution.py and tests/test_oq_11_name_index.py. Builder and data are unchanged in the fix round. The full branch ab1d9130..96e90925 touches only the five boundary paths. No existing test and no golden-seam file is edited. Fatal ruff (E9,F63,F7,F82) is clean on all four .py files, run once through bounded_run (0 survivors).
- `_record_carries` behaves exactly as before. The hmdb branch is untouched. For the other kinds, `normalize_index_id` uses the same normalizer table and the same `normalize_empty` default as the old body. A probe compared it with a literal re-implementation of the 47805d53 body on 20 cases (scratch `probe.py`). All 20 give the same answer and the intended one, including:
  - HMDB padding, the 5-digit form and lower case match; HMDB0000300 does not match HMDB0000030.
  - ChEBI matches with or without the prefix and in any case; 159560 does not match 15956.
  - KEGG `cpd:` and lower case match.
  - PubChem matches an int value and padded spaces.
  - DrugBank is case-sensitive.
  - Empty and None ids never match.
- Duplicate refusals, inside one lookup: the two ChEBI spellings both normalize to "15956", so the per-call check `refusal not in refusals` files them once.
- Duplicate refusals, across passes: the check at the report (compound_resolution.py:301-305) uses equality on (name, index, normalized id, record_id, record_name, reason). Measured end to end through `resolve_compounds_prefreeze` with the test's index: 3 passes, biotin looked up 3 times, 3 refusals per lookup. The report holds exactly 3 entries (chebi 15956, hmdb HMDB0000030, kegg C00120). 47805d53 would have filed 3 × 4 = 12. H+ is still renamed to "Hydrogen Ion".
- The de-duplication keeps different facts apart (probe):
  - the same row whose HMDB variants lead to two different records gives 2 entries;
  - the same value in the chebi and pubchem indexes gives 2 entries;
  - two rows with different names and the same id give 2 entries;
  - two rows with the same name and the same id give 1 entry. That is the same fact: entries never carried a row pointer, so nothing that told the rows apart is lost.
- The key needs no hashing: membership is tested with `==` on plain dicts of str, int and None, and every value is always present.
- `self.refusals` is gone, so nothing builds up on the cached `default_name_index()` object (review-1 nit 2 is resolved).
- The only production caller, `_canonicalize_compound_offline`, passes a fresh list for every row.
- The four test fakes accept the new `refusals=` keyword: test_c030a `**_ids`, test_c052 `**ids`, test_prefreeze_compound_resolution `**ids` (which records only `ids.get("chebi")`), test_c082 `**_kwargs`.
- tests/test_pwml_writer.py uses the real class with an optional keyword it never passes, and its `_offline_index` fixture is consistent: 900 carries HMDB0000115, 901 carries HMDB0000902. The new signature cannot break it.
- A caller that passes no list is still safe: the hit is refused and the lookup returns None (probe). Only the report entry is not written. No other caller exists in src/.
- The report key is still `resolution_report.name_canonicalization.compounds_refused`. It is written only when something is refused and is absent otherwise (probe step 6 and test :97). Nothing in src/ reads `compounds_refused`, so the normalized `id_value` moves no pinned shape.
- The new end-to-end test bites:
  - On 47805d53 it fails twice over: the 12 entries contain repeats, and both ChEBI spellings give "chebi" twice per pass, so the uniqueness assert and the `["chebi","hmdb","kegg"]` assert both fail.
  - The unit test at :57 would also fail there with a TypeError on `refusals=`.
  - On ab1d9130 (no guard) the first assert fails, because biotin is renamed "Not Biotin".
- Test log oq11-r1.log ran on the committed code:
  - it prints `HEAD 718beb81` and its pins show expected_tree C:/t/oq/OQ-11 and t2pw from that src;
  - the three changed files' mtimes (23:19:29-46) are before the commit (23:19:57) and the run (finished 23:27), and the worktree is clean now.
  - Counts: 9 passed, 13 passed, and 293 passed / 6 failed; BW_EXIT=0, FINAL SURVIVING COUNT 0.
- The six failing ids are exactly the six of the b-rest section of OQ-11-f1.log. All 186 golden-digest lines (leg path, expected and actual; 87 "actual" digests) extracted from oq11-r1.log are byte-identical to those of b-rest (`diff`: identical). Tree B (oq/int 3dd2a394) differs from ab1d9130 only by OQ-10 (map_ids.py plus its own test), as review 1 noted.
- Replay evidence: the fix-round diff removes only biotin's `CHEBI:15956` guard-only refusal (6 to 5 entries). No `renamed` field moved. Counts of `"renamed": true`: biotin old 1, guard 0, new 0; urea_cycle 6 / 6 / 6; irinotecan 0; artemisinin 0.
- RESULT doc corrections are true:
  - 162 = 29+28+58+29+18 at base and 156 at head, with 55 records (probe on `git show ab1d9130:data/...` and the head file).
  - `src/build_pathwhiz_id_db.py` is the 5-line shim, and nothing imports it.
  - Record 20 is "Biotin" with all six ids in the biotin leg's final_mapped.json:1650-1677.
  - Compound 14 "ATP" has all ids empty, and no index entry points at it, at base or at head.

Not checked:
- I did not run the new test file against a 47805d53 source tree. The "fails on 47805d53" claim is reasoned from the code and backed by measurement: 3 lookups per run on head × 4 raw refusals per lookup at round 1 = 12, which matches review 1's measured 12.
- SMOKE (511) on the merge result: the orchestrator's gate, not run here.
- No re-render of drawings or SBML. The fix round changes only report entries, not the payload.
