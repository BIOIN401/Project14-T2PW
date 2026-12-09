VERDICT: APPROVE
Reviewed: oq/OQ-02-stage-seam 2ab0f09a..f5718db0 (code b9cf7f7c + 3d97586b, docs 38e6a899 + f5718db0)

No blocking finding. With STAGES empty the change is inert on every path. I checked that by reading the code and by
re-running base against head on the four study pathways. The three should-fix items below sit on the path that turns
on when the first stage is registered. All three must be fixed before OQ-40 (or any task) adds an entry to STAGES on
oq/integration.

Findings (most severe first):

  [should-fix, precondition for the first registered stage; outside this boundary] src/t2pw/service/postpipeline.py:1487-1491
  (review-1 item 3a): stage reports and stage errors still never reach disk in a live run. They are now in
  `state["final_payload_fill_report"]`, and that mapping is thrown away in both live paths:
  - Web server: `service/pathway.py:run_pathway` -> `run_paper` (:514 `state = {}`) -> `_drive` -> `post_run.run_post_pipeline(state=state)`
    -> `run_post_pipeline_sbml_artifacts(state=state)`. After the run, `run_pathway` reads only `state["refinement_graph_bytes"]`
    (:580). `bridge._to_result` writes only `outcome.artifacts`, so the key dies with the local dict.
  - Batch service engine: `batch/driver.py:2428 run_one_pathway` returns `pathway.run_paper(...)[0]`. The state dict is
    discarded.
  - Streamlit: the key stays in `st.session_state` for the session. It is never cleared, so it goes stale when a later
    run raises before line 1487 or runs with T2PW_FINAL_PAYLOAD=0. Nothing reads it today.
  Failure scenario: OQ-40 registers a stage that raises KeyError on one night-run paper. The payload is correctly rolled
  back, but no file in the leg directory or job directory says so. The night's result looks like "the stage found
  nothing", which is the silent loss RULES forbids. The same applies to `output_stages_rolled_back_after_resolver_error`.
  What a follow-up must touch: one place, `src/t2pw/batch/driver.py::_add_common_artifacts` (:1769). Mirror the
  `reaction_verifier_report` precedent at :1775-1777:
  `fill = _ss(at, "final_payload_fill_report")`, then if it is a non-empty dict set
  `out["final_payload_fill_report.json"] = _json_text(fill)`.
  That one change covers every engine:
  - service engine: `pathway._drive` builds `at = SimpleNamespace(session_state=state)` (:246) and calls
    `_add_common_artifacts` after the post-pipeline step (:387);
  - batch: `runner.py:1211` writes `outcome.artifacts` into the leg dir;
  - web: `driver_bridge._to_result` -> `runner.write_artifacts(out_dir)` (:243). The file also becomes a `report_paths`
    download on the job page;
  - AppTest engine: it reads `at.session_state`.
  Things the follow-up must decide:
  (a) T2PW_FINAL_PAYLOAD is on by default, so this adds a file to every run. Write it only when `output_stages` is
      non-empty or a rollback key is present, or check the artifact-set pins and required-artifact lists first.
  (b) Stage reports must be JSON-serialisable (`_json_default` covers most cases).
  (c) Clear the key at run start, as `reset_quarantine_state` does for its keys.
  Is the present state safe to build on? Safe to DEVELOP stages on: the kit and the tests call `apply_output_stages`
  directly and see every report. Not safe to SHIP a registered stage and judge it from a live run until the follow-up
  lands.

  [should-fix] src/t2pw/service/final_payload.py:392 (review-1 item 3b): `pre_stages[0] != payload` is evaluated after
  the resolver has already run on `payload`, and `run_prefreeze_resolution` mutates in place canonicalizer by
  canonicalizer: compounds commits its renames, then species can still raise (prefreeze_resolution.py:1601-1778). So
  "did the stages change anything" is answered wrongly whenever compounds committed before species refused. In that case
  the code rolls back stages that changed nothing, calls the resolver one extra time (a second PathBank-DB pass), and
  writes `output_stages_rolled_back_after_resolver_error` and `output_stages_rollback_retry_failed`, blaming the stages.
  Reproduced (scratch `C:/t/vis-runs/scratch/oq/review2-OQ-02/check.py`, output `check_out.json`, bounded, 0 survivors).
  Inputs: real biotin `final_mapped.json`, one registered no-op stage, and a resolver that renames a compound in place
  and then raises PrefreezeResolutionError.
  Result: 3 resolver calls instead of 2 (2 with STAGES empty), both stage-rollback keys set, `output_stages` = `{"noop": {"changed": 0}}`.
  The final payload and the propagated exception are still correct, so this is a cost and a false record, not wrong
  output.
  Fix: decide `stages_changed` before the first `resolve(payload)`. Either compute
  `stages_changed = bool(pre_stages) and pre_stages[0] != payload` above the `try` and test that flag in the `except`,
  or have the hook drop its snapshot when `apply_output_stages` left the payload equal to it.
  Test: a no-op stage plus a resolver that mutates and then raises must give 2 calls and no `output_stages_*` key.

  [should-fix] src/t2pw/service/final_payload.py:352-353 with final_payload_stages.py:21-22 (ctx contract for OQ-40..50):
  `offline` disagrees with the layer's own LLM gate. `final_payload_compartments._llm_gate` (:285-298) blocks an
  injected `chat_fn` only under `T2PW_FINAL_PAYLOAD_BUDGET_S=0`; `T2PW_OFFLINE_CURATOR` blocks only `chat_fn=None` (the
  real client). ctx sets `offline=True` whenever the curator variable is truthy, and the docstring says a stage "must
  make none [LLM call] when offline is True", injected or not.
  Failure scenario: the kit, or OQ-40's tests, run with T2PW_OFFLINE_CURATOR=1 (required for deterministic runs) and
  inject a deterministic `chat_fn`. L7 and locations use the injected function in that same run, but a stage that
  follows the contract never runs its "choose among DB candidates" path. Its LLM branch is then checked nowhere offline,
  and the replay differs from a live run, where the variable is unset.
  Fix: one rule, the gate's. Either set `offline = _env_budget() == 0 or (chat_fn is None and curator truthy)`, or
  document "offline = no call to the real client; an injected chat_fn may be used" and tell LLM-choosing stages to call
  `_llm_gate(state, chat_fn, fetcher)` themselves, which also brings the job-deadline and network-down gates.
  Update `test_the_hook_runs_after_every_existing_step_and_builds_ctx` (:135-144), which pins today's divergent value.

  [nit] docs/output_quality/results/OQ-02.md: three lines in the main sections are stale. The Review 1 section corrects
  them, but a later worker reading the top would be misled:
  - :12-13 still describe the helper as per-stage only;
  - :17 gives `offline` as the curator variable only;
  - :36-37 say the report goes to "a variable that nothing else reads".
  Also, :88 claims "the equality check covers" the no-op case. The second finding above shows that it does not.
  [nit] final_payload_stages.py docstring: it does not say that the stages run only when T2PW_FINAL_PAYLOAD is on.
  `maybe_apply_final_id_fill` returns `{}` at :296-297 before the hook. One line would save a later task an hour.
  [nit] tests/test_oq_02_stage_seam.py:115-122: the "byte-identical" test compares flag-on with flag-off on the head
  tree. It would not catch a hook that mutates the payload outside `apply_output_stages`. The real proof is the replay,
  which I re-ran (see below).
  [nit] tests/test_oq_02_state_persist.py:58: `parametrize("report", [{}, None])` maps both values to `{}` via
  `report or {}`, so the two cases are the same test.

Review-1 findings, checked against the code (not the answer):
  (1) Fixed. `non_idempotent_stages` (final_payload_stages.py:66-98) applies the whole list once and twice through
      `_run`, the same per-stage rollback `apply_output_stages` uses, and reports `"<list>"`. A raise on a second
      application keeps the first-pass result (:90-93). Tests :172-200 use the reviewer's tag+rebuild toy, which fails
      on the old helper.
  (2) Fixed, apart from the `offline` semantics above. `cache`, `today` and `chat_fn` are None in the live path, and the
      docstring says None means "use the default". `offline` includes `_env_budget() == 0`. `state` and `organism` are
      carried. Tests :203-226.
  (3a) Partly fixed. The report reaches `state`; it does not reach disk (first finding).
  (3b) Fixed in shape, with a wrong trigger condition in one case (second finding).
  Nits: the "19 cases" claim is corrected (25 is right: I counted 13 functions plus 3 parametrised groups). The
  `importlib.reload` call is gone; STAGES is now monkeypatched per test.

Checked and found sound:
  Boundary: the source changes are only final_payload_stages.py (new), final_payload.py (the hook, `stage_snapshot`
    and the prefreeze rollback) and postpipeline.py (the one call site); tests only tests/test_oq_02_*.py. Code and
    docs are in separate commits. No existing test or golden-seam file is edited, and no `*quarantine_report.json`,
    cache or secret is in the diff.
  Unchanged path, re-verified on real data myself: base `2ab0f09a` final_payload.py (via `git show` into scratch)
    against head `maybe_apply_final_id_fill`, on biotin, irinotecan, urea_cycle and artemisinin `final_mapped.json`,
    offline. The SHA-256 is identical on all four, and the fill changed every payload, so the comparison is not
    vacuous. The only difference is the extra report key `output_stages: {}`, and the report's only consumer is the
    new state write.
  prefreeze with STAGES empty or the flag off: no snapshot is taken (`_stages.STAGES and ...` is falsy), so
    `pre_stages` stays empty, the `if` at :392 is skipped, and the base sequence runs (fill, `==` check, resolve,
    full restore, resolve). The resolver call count (2 in my B3 run), the exception type propagated, and the
    `written` / `restored_after_resolver_error` keys are the same as base.
  `stage_snapshot` is a named keyword, so it cannot leak through `**kw` into `apply_final_id_fill` or
    `maybe_apply_final_pathway_meta`. No other caller passes it.
  New path: the pre-stage snapshot is a deepcopy taken immediately before `apply_output_stages`, after L8, so it is
    neither stale nor shared with the live payload. The retry runs on exactly the payload the base code would have
    resolved first (fill applied, no stages), so it cannot mask a refusal unrelated to the stages: if the retry
    succeeds, the stages caused the refusal. A non-PrefreezeResolutionError on the retry propagates with the fill
    kept rather than restored. The run fails either way.
  Fail open per stage and the flag behave as the brief says. `output_stages_enabled()` mirrors
    `final_payload_enabled()`.
  The hook sits after merge (L6), L7, locations and L8, and the tests prove that order.
  Tests test something: the prefreeze rollback test fails on base (a full restore would bring the 2 unmerged reactions
    back). The list-idempotence test fails on the old helper.
  No-LLM safety of the new tests with the curator variable deleted: the toy payload's reaction sits in a placed state,
    so neither L7 nor locations builds an LLM item. The deadline test uses an epoch-1 deadline, which blocks the gate.
  Fatal ruff (E9, F63, F7, F82) on the five changed .py files: clean.
  Test runner log `C:/t/vis-runs/logs/oq/OQ-02-f2.log` (tree f5718db0, status clean): f1 500 passed; persist 3;
    c052 13; golden g1 2, g2 8, g3 4, g4 24; equivalence e1 8, e2 14, e3 6. Every EXIT is 0, BW_EXIT=0, 0 survivors,
    heavy lock released.

Not checked:
  SMOKE (511): not run by me or by this runner; the merge run must cover it.
  `test_oq_02_state_persist.py` installs the repository's streamlit stub. Batched with AppTest files in one process it
    breaks them, as `test_c052_*` already does (the RESULT doc reports 6 such failures). Any chunk definition that
    globs tests/ needs it run alone. Recording that in TEST_MATRIX is not in this task's boundary.
  No live pipeline run (no LLM allowed). The live ctx values and the fate of `state` were established by reading the
    call chain: pathway.py, post_run.py, driver.py and driver_bridge.py.
