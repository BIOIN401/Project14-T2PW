VERDICT: APPROVE
Reviewed: oq/OQ-18-chebi-crosscheck d328b6d8..da9371b7 (fix-round code 32058ef2, test fix 1ec7940c, evidence 31a3982e); merge preview C:/t/oq/OQ-18-merge e7d8ba0c
Reviewer: fresh independent Opus review, round 2, 2026-12-11. No code edited, nothing committed. I read the diff and every caller before I read the RESULT doc.

## Findings (most severe first)

No blocking finding. Fixes a, b and c are correct on every path that ships, with one exception: the last-resort restore path (first should-fix below).

[should-fix] src/t2pw/service/final_payload.py:448: the last-resort restore path (`payload.update(snapshot)`, `return resolve(payload), report`) is the
  one `resolve()` call site that `after_resolver` does not wrap. Of the four `resolve()` calls (:428, :433, :442, :448), only :448 runs no second pass.
  So the docstring claim "every shipped id is checked" (final_payload_stages.py:57) and RESULT (a) "Every shipped id is seen" are not true there.
  Failure scenario: the resolver raises `PrefreezeResolutionError` after the fill, and either no stage changed anything or the rollback retry at
  :442 also raises. The pre-fill snapshot is restored and `resolve()` runs again and succeeds. During that run the resolver can match a novel row
  ("SN38") to PathBank 40474 by name and stamp CHEBI:161315. That wrong id then ships, and no pass checked it. On the retry-failed branch the report
  also still holds the first pass's `output_stages.chebi_crosscheck` entries with `action: "removed"` for ids the restore has just put back.
  This is fail-open and rare, and it behaves like a flag-off run (which is the intent of this path). That is why it is not blocking.
  Bounded fix, either of:
  (1) `return after_resolver(resolve(payload)), report` at :448. A ChEBI pass after a resolver that has already succeeded cannot make the resolver fail.
  (2) Keep the code. Write the exception into final_payload_stages.py:55-57, final_payload_chebi_check.py:19-20 and the RESULT doc.
  Check: a test with a resolver that raises twice and then stamps 105985, for (1) asserting the id is dropped, for (2) asserting it ships and that this is documented.

[should-fix] docs/output_quality/evidence/OQ-18/replay.py:91-104 and RESULT :24 ("128 of 128"): the proof is tautological. It strips the ids and then
  restores the same rows. In detail:
  - `checked = shipped - unchecked` comes from one direct `crosscheck_chebi` pass on the saved payload with the complete committed answers, so
    `unchecked = 0` by construction. All it shows is that `_ids_of` reads the top-level `chebi_id`.
  - The "simulation" runs pass 1 on a copy with every id stripped, puts back `compounds = deepcopy(rows_b)` (the exact saved rows), runs the same
    function through `run_stage_again`, and asserts the result equals the direct replay. Same function on the same input, so equality holds by determinism.
  - It never calls `prefreeze_with_final_fill`, the `ctx_out` plumbing, a resolver, or any rollback path.
  What does prove (a) on the live seam: the code (after_resolver at :428/:433/:442) plus the unit tests that go through
  `fp.prefreeze_with_final_fill` with a resolver that stamps an id (`test_a_wrong_chebi_id_the_resolver_stamps_after_the_first_pass_is_checked_and_dropped`,
  `test_every_shipped_chebi_id_is_judged_by_one_of_the_two_passes_even_with_no_network`, `test_the_second_pass_also_runs_when_the_resolver_refuses_once...`).
  Fix: in the RESULT doc, call the replay "the stage judges all 128 saved top-level ids when the answers exist". Name the seam tests as the
  proof of (a). Do not present the strip-and-restore run as a live simulation.

[should-fix] docs/output_quality/results/OQ-18.md is stale in several places:
  - :34 still says "No other source file touched" and "27 test functions". The fix round changed `final_payload.py` (`ctx_out`, `after_resolver`) and
    added `run_stage_again` / `_run_one` to `final_payload_stages.py`. The test file now has 43 test functions.
  - `final_payload.py` is outside the brief's boundary ("No change to ... final_payload.py"). Review 1 said to record it as an open question. The
    orchestrator then sent it back to be closed before merge (LEDGER row OQ-18). That is in effect a boundary amendment, but the RESULT doc does not say
    so. The edit itself is 30 lines of plumbing, contains no biology, and I accept it.
  - :11 "all three resolve() call sites" (there are four; see above).
  - :11 and final_payload_chebi_check.py:20 "the second pass only judges what is new": false. Pass 2 judges every id again, cheaply through the cache
    that pass 1 filled. Its report lists every pass-1 flag and every pass-1 unchecked id again, so a reader who adds `chebi_crosscheck` and
    `chebi_crosscheck_after_resolver` together double-counts.
  - :31 "the seam rolls all stage changes back and retries (a wrong id then returns...)": the retry is now checked again. Only the restore path at :448 is not.

[nit] tests/test_oq_18_chebi_crosscheck.py:529 `test_a_canary_refusal_by_the_budget_reports_the_refusal`: `Refusing` refuses the FIRST request, so the
  run never reaches a 404 and never asks the canary. The canary's own refusal branch (final_payload_chebi_check.py:84, `fetcher_refused` vs
  `chebi_canary_failed`) is untested. To test it, use a fetcher that answers None for the id and refuses the canary.
[nit] tests/test_oq_18_chebi_crosscheck.py:480 `..._chebis_circuit_opened_by_failures_keeps_the_rest`: before the fix it goes red only on the report shape
  (`stopped == ""`, no `reason` key). The old code also kept all 5 ids. So it is not a red test for the behaviour. The other three (b) tests are.
[nit] final_payload_chebi_check.py:97: the host circuit is keyed on netloc. `www.ebi.ac.uk` is shared with QuickGO (sources.py:14). If QuickGO fails
  `breaker` times during the fill, ChEBI is skipped and reported as `chebi_circuit_open`. This is fail-safe, and `_Budget` would refuse those requests
  anyway, but the reason name is misleading.
[nit] final_payload_chebi_check.py:252 (pass 2 only): `_strip_id` pops `db_row["chebi_id"]`. In a live run `db_row` is the same dict object as the row's
  `db_match["chosen"]` and as the resolver report's `db_resolution.compounds[i]["chosen"]` (db_resolver.py:452-458). `_withhold_refused_identity` copies
  only shallowly, so the resolver report also loses what PathBank's row said. A replay of the JSON keeps it in `db_match.chosen`. No exporter reads it
  (writer.py:1565 reads db_row/chebi_id/mapped_ids), so the only effect is a gap in the audit trail.
[nit] final_payload_chebi_check.py:329-367: an "again" drop increments `dropped` but writes no entry, so the counts and the entry list disagree on that pass.
[nit] final_payload_chebi_check.py:56: `3 #` (one space before the comment); the other lines use two.

## Checked and found sound

- (a) `prefreeze_with_final_fill` (final_payload.py:396-448) and its only live caller, postpipeline.py:1485. The resolver mutates `final_export_payload`
  in place and returns its report, so `after_resolver` runs on the payload that is frozen and exported. The ctx is captured only when STAGES is
  non-empty and the stages flag is on. With STAGES patched to other stages (test_oq_02_*), `run_stage_again` returns None and adds no key.
  `run_stage_again` fails open per stage, through the same `_run_one` snapshot and restore. `_run` is equivalent to the old loop.
- (a) Second-pass correctness after the resolver:
  - A renamed row is judged on `raw_name` and the query names; its database `name` is excluded from the paper names.
  - The `_preserve_original_names` / `_consolidate_rows` synonyms are paper spellings.
  - A pass-1 drop that `_consolidate_rows` refilled from a merged row (`survivor[field] = deepcopy(value)`) is caught by the "again" branch.
  - Re-running the resolver later (postpipeline.py:2050, writer.py:3502) does not stamp a dropped id back. `_withhold_refused_identity` runs first, and a
    stamped row now has `pathbank_compound_id`, so it takes the legacy branch (compound_resolution.py:935), which keeps the row's ids.
  - The rollback-retry path (:436-442) restores the pre-stage payload, re-runs the resolver, and then the second pass drops the wrong id again.
- (b) `_Budget.open_hosts` is keyed on `urlsplit(url).netloc.casefold()` (final_payload.py:104), and the stage reads it the same way.
  - A cached record is still served when the circuit is open.
  - `stopped` is sticky for the pass.
  - The canary request itself goes through `_Budget`, so it is refused when ChEBI's circuit is open or the budget is spent.
- (c) The canary:
  - It is asked only on the first 404, once per pass, directly through `fetcher.get_json`, never from the cache. There is no cache layer inside
    `_Budget(UrllibFetcher)`, and the test with a cached water record proves the cache is bypassed.
  - It must return a record whose `chebi_accession` is 15377.
  - If the canary fails: that 404 and every later uncached request become `_NoAnswer` (ids kept, `unchecked_ids` with a reason, `skipped` set).
    Contradicted drops from real 200 records still stand. That is correct.
  - A real first 404 with a good canary is dropped (tested).
  - `UrllibFetcher` returns None only for HTTP 404 (http.py:76). A cached negative is never read as a 404 (`_record` check).
- Refusals are recorded: `_drop` writes `rejected_mapped_ids` and returns whether `honoured_refused_ids` honours it. `refusal_recorded: false` is reported. No double report.
- Red without the fix:
  - pa: KeyError on `chebi_crosscheck_after_resolver`. A real red; the key exists only with the fix.
  - pb: three of four tests are real behaviour reds (the old `circuit_open` pre-check asked nothing).
  - pc: the route-less fake drops every id without the canary, so those are real reds.
  - Read from the logs C:/t/vis-runs/logs/oq/OQ-18-pa/pb/pc.log (T2PW from C:/t/oq/OQ-18-proof, BW_EXIT=1) and checked against the code by reading.
- Boundary and mechanics:
  - Source changed only in final_payload_chebi_check.py, final_payload_stages.py and final_payload.py (see should-fix 3).
  - No existing test and no golden-seam file is edited.
  - No biology code outside the boundary.
  - No secret, cache or `*quarantine_report.json` in the diff. No new dependency, no LLM call, no DB access in the stage.
- No output gets worse:
  - The canary only removes drops (404s are believed less often).
  - (b) only adds checks that used to be skipped.
  - Pass 2 applies the same rule. On the saved payloads, the 9 ids the resolver stamped are kept (7) or flagged (2); none is dropped.
  - Replay drop set unchanged: irinotecan 105985, SN-38 161315, CoA 1146900 x3.
- Test logs (counts read with grep):
  - OQ-18-f4: 495 passed, 3 failed. The 3 are the known base failures in test_compound_resolution_extraction.py. Survivors 0.
  - OQ-18-mp on e7d8ba0c: the same result, 495 passed and 3 failed.
  - OQ-18-s3 on 4bcff8e6: SMOKE 511; golden 2/8/4/24; equivalence 8/14/6; vision 456+1 skipped; web 85; SUITE_DONE.

## Not checked

- After the fix round, these test files were not re-run on the new seam code: the brief's test_oq_40, l6, l7, l8, vis30, vis18, test_oq_02_state_persist
  and oq_14. Review 1 ran them on the pre-fix code (OQ-18-rv1, all pass). My queued job OQ-18-rv2 (scratch C:/t/vis-runs/scratch/oq/review-OQ-18b/rv2.sh)
  never got the heavy lock, which was held by other jobs, and died unstarted. I found no surviving process. Risk is low: in those tests pass 2 repeats
  pass 1, and pass 1 is idempotent.
- A real-data run of the live seam on the 4 study payloads (seam_real.py in the same scratch dir: fill, both passes, resolver with NO_DB_RESOLVER,
  committed answers). It was queued as OQ-18-rv2seam and also never ran.
- The live-ChEBI replay, the kit before/after, and a live pipeline run (none allowed by the brief).
