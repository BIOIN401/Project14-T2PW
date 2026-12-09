VERDICT: APPROVE
Reviewed: oq/OQ-11-name-index ab1d9130..47805d53 (code commit 9bcc7571)

Findings (most severe first):

  [should-fix] src/t2pw/pwml/compound_resolution.py:296-303: each refusal is written once per pre-freeze resolution pass, so the report lists every refusal two or three times. `_resolve_to_fixed_point` (prefreeze_resolution.py:746-766) calls `_resolve_compound_rows` until the rows stop changing. It then cuts back only the logs named in `_REPORT_LOG_PATHS` (:620-625). `name_canonicalization.compounds_refused` is not one of them. A refused row never gets a `db_row`, so every pass looks it up again and appends again. Inside a single pass, ChEBI is also refused twice for one id, once as "15956" and once as "CHEBI:15956".
    Failure scenario (measured, scratch `check_data_and_guard.py` step 6): an index whose HMDB, KEGG and ChEBI entries point at a record that carries none of them, plus a consistent H+ record. A payload of `biotin` (3 ids) and `H+`, run through `resolve_compounds_prefreeze` with `NO_DB_RESOLVER`, takes 3 passes. Result: `compounds_refused` has 12 entries for one row and 3 identifiers. H+ is still renamed to "Hydrogen Ion" and biotin keeps its name, both correct; only the record is inflated.
    The inflated list reaches `pwml_prefreeze_resolution_report.json` (writer.py:3532) and the Streamlit copy (postpipeline.py:2106). It goes against the module's own rule at prefreeze_resolution.py:617-619: a re-run must not make the record claim more consultations than decisions. The committed file produces no refusals today, so nothing is persisted now. The bug appears on the day the data goes bad again, which is the case the guard exists for.
    Bounded fix, inside the boundary: at the append site, skip a refusal already present for the same (row name, index, normalized id, record_id). Normalize the id with the same function `_record_carries` uses, so "15956" and "CHEBI:15956" collapse. Add one test that runs `resolve_compounds_prefreeze` (not only `_canonicalize_compound_offline`) on a contradictory index and asserts exactly one entry per refused identifier.

  [nit] src/t2pw/pwml/name_index.py:72: `refusals` lives on the shared, process-cached `default_name_index()` instance and is never cleared. The resolver finds its own refusals by list length (compound_resolution.py:296-299). In one process that serves concurrent sessions (Streamlit runs a thread per session), session A could file session B's refusal under A's row, and the list grows for the life of the process. The web worker runs jobs in subprocesses (web/worker.py:135), so this does not affect the server today. Returning the refusals from the lookup, or passing in a list to fill, would remove both problems.

  [nit] docs/output_quality/results/OQ-11.md:92: "`src/build_pathwhiz_id_db.py` is a second copy of the builder with the same last-wins flaw" is wrong. That file is a 5-line shim that re-exports `t2pw.mapping.build_pathwhiz_id_db` and calls its `main()`, so it already runs the fixed builder. Nothing in src/ or tests/ imports it.
    Also at :9 and :28, "6 of 115 index entries": the base file has 162 compound index entries. 115 covers only HMDB, KEGG and ChEBI, but two of the six bad entries are PubChem and DrugBank.

  [nit] (observation, not a defect) Record 20 could have been repaired instead of cut loose. In the saved biotin run, `final_mapped.json` lines 1650-1677 show a live PathBank candidate `pathbank_compound_id 20, name "Biotin"` that carries all six removed ids. So id 20 is Biotin in PathBank, and "glycogen" is a local sample id with no external ids that overwrote it; compound 14 "ATP" in the same file has that shape too. Removing the entries is the safe direction the brief allows. The only cost is that "biotin" no longer gets the case-only rename to "Biotin".

Checked and found sound:
- Boundary: the code and data diff touches exactly name_index.py, compound_resolution.py, build_pathwhiz_id_db.py, data/pathwhiz_id_db.json and tests/test_oq_11_name_index.py. Everything else is the RESULT doc and evidence. No golden-seam file, no existing test, no cache, no `*quarantine_report.json`, no new import or dependency. Fatal ruff check (E9,F63,F7,F82,F401,F841) is clean on all four .py files.
- Cause, not symptom: the guard compares the looked-up identifier with the same field on the record it reaches, for any record. No molecule, name or id is hard-coded.
- Guard comparison (scratch `check_data_and_guard.py` step 3, 18 probes), all as intended:
  - HMDB: with or without zero padding, the 5-digit form and lower case all match; HMDB0000300 does not match HMDB0000030.
  - ChEBI: with or without the `CHEBI:` prefix, and lower case, all match; 159560 does not match 15956.
  - KEGG: the `cpd:` prefix and lower case match.
  - PubChem: an int value and padded spaces match.
  - DrugBank and PubChem compare case-sensitively. This cannot refuse correct data, because the index lookup itself is an exact match and both builders write the index key and the record field from the same value.
  - Empty ids never match.
- Not too strict: on the committed file, all 156 index entries resolve through `compound_canonical` to their own record, with 0 refusals (step 4). That covers the H+ case: record 40034 "Hydrogen Ion" with HMDB0059597, C00080 and 15378.
- Fall-through after a refusal: the next id is accepted only if its record carries that id, the same evidence a first-try hit needs at base. No path reaches a record that carries none of the row's ids.
- Data, base vs head, compared over every leaf of every section:
  - exactly 6 entries removed, all pointing at 20 (hmdb HMDB0000030, kegg C00120, chebi 15956 and CHEBI:15956, pubchem 171548, drugbank DB00121); nothing added or changed;
  - base: those 6 are the only inconsistent entries of 162, by an independent oracle and by the guard alike;
  - head: 0 inconsistent, no entry points at 20, and no record carries a biotin id.
- What a biotin row gets now: no index hit, so no rename, no refusal and no `name_canonicalization` entry; the paper's name is kept. It does not appear in the IR preflight either, because the row carries `pathwhiz_id` 20 (ir.py:1332). Nothing is lost; the row simply is not renamed.
- New code on the base file refuses exactly those 6 lookups, so the guard alone would have stopped "glycogen" (step 5).
- Builder: a reused id with different content prints a warning to stderr and `continue`s before writing any index entry, so the first record and its index entries stay consistent. Re-indexing an identical duplicate is harmless. First-wins is the right choice: deterministic, and it never leaves an index entry pointing at a record without that id. The cost is that a later, more complete copy of the same compound is dropped, with the warning shown.
- Report path: refusals go to `resolution_report.name_canonicalization.compounds_refused`, which is persisted in `pwml_prefreeze_resolution_report.json`. Fake name indexes in other tests have no `refusals` attribute; `getattr(..., None)` copes with that.
- No golden or pinned shape changes. No committed leg fixture under runs/ or runs_verify/ carries any of the six ids. Comparing the a-rest and b-rest sections of OQ-11-f1.log, all 87 drifted "actual" golden digests are byte-identical with and without the change (scratch `compare_log.py`). So the already-red golden pin hides no change from this diff.
- Pre-existing failures: the runner log is complete (BW_EXIT=0, 0 survivors). a-rest and b-rest fail the same 6 ids, and every other assertion line matches once paths are stripped. Reasoned one by one:
  - `test_leaf_helper_copies...` stops at the VIS-18 `_first_nonempty` drift. The diff touches none of the 9 leaf helpers and not ir.py, so the helpers checked after it cannot have changed.
  - The golden digest test is covered above.
  - The coverage test and the non-vacuity test fail on the leg corpus, which the diff does not touch.
  - `test_prefreeze_third_export_seam` fails on call order; `test_eval_v2_metrics` fails on an import scan. Neither depends on these files.
  - tests/test_pwml_writer.py was not in the run set. Its name-index fixtures are consistent.
- Required behaviour has tests, and they bite. The guard tests, the resolver no-rename test, the file-wide consistency test and the builder test all fail on base. oq11-n1.log shows 7 of 8 fail on a base tree, which matches my reading; the one that passes is the consistent-rename test, which is expected.
- Replay evidence: re-run on the git-base data (sha256 dc4566...ebc7, identical to the implementer's base copy) and the committed head data, the output is byte-identical to the committed `rename_replay_before_after.json`. The only change: biotin no longer becomes "glycogen". The 6 urea-cycle renames are unchanged; irinotecan and artemisinin have none. "Before" is the new code with `_record_carries` forced to True, not the literal base code. It is equivalent, because the guard is the only change in `compound_canonical`.
- Rule slips: `git worktree list` shows no worktree under C:/t/vis-runs/scratch/oq/OQ-11. The base runs (oq11-n1/b1) ran against that temporary tree at the base, so the slips did not touch the result.

Not checked:
- SMOKE (511) on the merge result: not part of this review; it is the orchestrator's gate.
- No re-render of the four study drawings or SBML. The only payload change is biotin's name, which the renderer and SBML both read from the same row. OQ-50 owns which name is displayed.
- How record 20 came to say "glycogen": not provable without the source .pwml corpus. The local-sample-id overwrite above is inferred from the run evidence and eval_v2/reactions.py:447-452.
- Test runner tree B was C:/t/oq/int at 3dd2a394, not ab1d9130. It differs only by OQ-10 (mapping/map_ids.py plus its test), which these 15 files monkeypatch away or do not use. The implementer's own base runs used ab1d9130.
