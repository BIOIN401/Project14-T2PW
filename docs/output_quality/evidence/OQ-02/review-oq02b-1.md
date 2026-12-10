VERDICT: APPROVE
Reviewed: oq/OQ-02b-seam-followup 84e889c9..c8345be5 (code d5127483, docs c8345be5)

Every item that review 3 assigned to OQ-02b is resolved. The only behaviour change is a 7-line block in
`prefreeze_with_final_fill`. It is gated on `pre_stages` being non-empty, which needs a registered stage and the stages flag on.
So with `STAGES` empty (the shipped state) it is inert on every engine. The branch merges cleanly onto the current
`oq/integration` head d811959e: `git merge-tree --write-tree` exited 0 with tree 01371ea6. Integration has only docs commits
since 84e889c9.

Findings (most severe first):
  [nit] src/t2pw/service/final_payload_stages.py:35-37: the LLM rule says `_llm_gate(ctx["state"], ctx["chat_fn"], ctx["fetcher"])`
    with subscripts, but the ctx contract (:8) says any key may be missing in a replay or a test.
    Failure scenario: a stage author copies the rule literally and replays a bare `final_mapped.json` with `ctx={}`. That gives
    a KeyError. The seam catches it, so the stage is rolled back and its report becomes `{"error": "KeyError: 'state'"}`. The
    stage is then silently unusable in the replay it exists for.
    Fix: write `ctx.get("state")`, `ctx.get("chat_fn")` and `ctx.get("fetcher")` in that sentence.
  [nit] src/t2pw/service/final_payload_stages.py:41-44: "(the fill, merge, compartments and locations are kept), the resolver is
    retried once, and the only trace is `output_stages_rolled_back_after_resolver_error`" covers only the case where the retry
    succeeds.
    Failure scenario: the retry also refuses. `prefreeze_with_final_fill` then restores the full snapshot, which drops the fill
    too, calls the resolver a third time, and adds `output_stages_rollback_retry_failed` and `restored_after_resolver_error`
    (final_payload.py:416-421). Fix: one clause saying so.
  [nit, orchestrator, outside this boundary] docs/output_quality/briefs/OQ-40-rhea-anchoring.md:73-75 and :97 on `oq/integration`
    still contradict the seam's ctx contract: "No chat_fn: not anchored", and `offline` read as "cache only". LEDGER row 25 says
    the contradiction was corrected only in the OQ-40 dispatch prompt.
    Failure scenario: the OQ-40 reviewer is handed the brief file, not the dispatch prompt. They could flag correct
    `chat_fn=None` = real-client handling as a deviation, or pass code that skips anchoring when `chat_fn` is None.
    Fix: amend the brief file, or give the OQ-40 reviewer the dispatch prompt's correction explicitly.
  [nit] docs/output_quality/results/OQ-02.md (OQ-02b section, "Verification"): it cites `evidence/OQ-02/oq02b_r1.log`. That run
    was on HEAD 84e889c9 with the five files uncommitted (the log's own STATUS block shows this). The run on the committed head is
    `C:/t/vis-runs/logs/oq/oq02b-r2.log` (c8345be5, clean tree), with the same counts. The section also has no explicit
    "not verified" line.

Review 3, item by item (checked against the code):
  Finding 1 (docstring a-c): RESOLVED (two nits above).
    (a) Resolver after the stages, all-stages rollback, the single trace key, and advice to test through
        `prefreeze_with_final_fill`: present.
    (b) Live input is pre-resolver and replay input is post-resolver, so match on ids and synonyms and be idempotent on your
        own output: present.
    (c) `monkeypatch.setattr(final_payload_stages, "STAGES", ...)`: correct, since `_run` iterates `list(STAGES)`, the module
        global at call time. The append and slice-assign leak warning is present. The `cache=None` -> on-disk
        `<tree>/clean_model_cache` claim matches `clean_model/fill/cache.py:10` (DEFAULT_DIR = four levels above fill/, i.e.
        the tree root).
    No name, signature or ctx key changed.
  Finding 2 (OQ-40 brief vs ctx): orchestrator-owned, not in this boundary. The seam side is now stated in the docstring
    (:35-37), and it agrees with `_llm_gate` (final_payload_compartments.py:285-297). The brief file is still unamended (nit
    above).
  Nit 3 (report lost when the last resolve raises): FIXED at final_payload.py:388-394. The report is published right after
    the fill. It is the same dict object that the rollback keys are later written into, so the stored reference stays current.
    - Ordering: postpipeline.py:541-547 pops the key at the start of `run_post_pipeline_sbml_artifacts`, before the seam at
      :1485, so the early store is not wiped.
    - The success path still re-stores the same object at :1496.
    - `try/except` guards a read-only state.
    - The only live caller is postpipeline.py:1485. A grep of src, tests and docs finds no other.
    - The driver reads the key only through `_add_common_artifacts` (driver.py:1780-1784), which already publishes when
      `output_stages` or an `output_stages_*` key is present.
  Nit 4 (byte-identity baseline): FIXED. The baseline now runs with `sys.modules["t2pw.service.final_payload_stages"] = None`
    and the package attribute removed. So the hook's first statement (the import) raises, and the whole hook body (snapshot,
    ctx build, stages) is skipped.
    - The test asserts this (`ImportError`/`ModuleNotFoundError` in the baseline's `output_stages`).
    - It asserts the module is restored afterwards (`sys.modules[...] is fps`, `svc.final_payload_stages is fps`), so there is
      no leak into later tests.
    - A hook that mutated the payload while building ctx would now fail this test.
  Nit 5 (RESULT doc): FIXED. Line 35 now reads `5167c244056048db`. Line 124 now names only the interactive Streamlit session,
    and says AppTest builds a fresh state per leg.

Checked and found sound:
  Boundary:
    - Code commit d5127483 touches only `final_payload.py` (inside `prefreeze_with_final_fill`, the function review 3 named
      for the fix; OQ-02's boundary was already extended there), `final_payload_stages.py` (docstring only) and
      `tests/test_oq_02_*.py`.
    - Docs commit c8345be5 touches only the RESULT doc and `evidence/OQ-02/`.
    - No golden-seam or other existing test file is changed.
    - No cache, `.env` or `*quarantine_report.json` in the diff. No new dependency, network call or LLM call.
  Inert with STAGES empty, by reading:
    - `pre_stages` is appended only when `_stages.STAGES` is non-empty and `output_stages_enabled()` is true
      (final_payload.py:347-348). Otherwise the new block is skipped and the function is byte-for-byte the 84e889c9 logic.
    - Test `test_with_no_stage_the_prefreeze_seam_leaves_the_state_alone_when_the_resolver_refuses` asserts `state == {}`.
    - Test `test_with_no_stage_a_refusing_resolver_changes_nothing_new` asserts no key and no artifact.
  The new persist test fails without the fix (by reading):
    - On 84e889c9, nothing writes `state["final_payload_fill_report"]` before the last `resolve()` raises.
    - postpipeline pops the key at the start and never reaches :1496, so `_artifacts(state)[ARTIFACT]` raises KeyError.
    - On head it gives 3 resolver calls, `output_stages == {"toy": {"anchored": 1}}` and both rollback keys plus
      `restored_after_resolver_error`, which matches the code path at final_payload.py:404-421.
  Test runner log `C:/t/vis-runs/logs/oq/oq02b-r2.log`:
    - HEAD c8345be5, empty STATUS block, imports from `C:\t\oq\OQ-02b\src`.
    - f1 505 (504 + 1 new), persist 13 (11 + 2 new), c052 13.
    - Golden 2/8/4/24, equivalence 8/14/6, pins 283, replay exit 0, ruff "All checks passed!".
    - BW_EXIT 0, FINAL SURVIVING COUNT 0, heavy lock acquired and released.
  Merge onto `oq/integration` d811959e: clean (merge-tree exit 0). The integration commits since the base are docs-only.
  A/B evidence (`oq02b_ab_out.json`): identical SHA-256 on all four study payloads.
    - This is expected: `maybe_apply_final_id_fill` is unchanged in this diff.
    - It explains the SHA drift since 2ab0f09a. It is not proof of the new block, which reading covers.

Not checked:
  - I ran no tests myself. Every behavioural claim above is from reading the code plus the runner's r2 log.
  - I did not run the new persist test against the 84e889c9 `final_payload.py`. I judged its failure by reading, and the
    reading is unambiguous.
  - SMOKE (511) is not in the runner's set, so the merge run must cover it.
  - No live pipeline run and no LLM call (not allowed).
  - The early-published report reaching disk through a real AppTest or web leg with a registered stage is shown only by the
    harness test and by reading.
