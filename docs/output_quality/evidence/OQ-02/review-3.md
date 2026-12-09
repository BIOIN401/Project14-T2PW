VERDICT: APPROVE
Reviewed: oq/OQ-02-stage-seam 2ab0f09a..8df82552 (round 3 = f5718db0..8df82552: code 342673fd, docs 8df82552)

Safe to register the first real stage on: YES, once finding 1 (a docstring paragraph) is added and the OQ-40 brief is
reconciled with the ctx contract (finding 2). Neither is a code defect in the seam. With STAGES empty the change is
inert on every engine. I checked that by reading the code and by re-running base against head on real data myself.

Findings (most severe first):

  [should-fix, docs, before OQ-40 registers] src/t2pw/service/final_payload_stages.py:1-37 (module docstring). A stage
  author reading only the docstring will get three things wrong:
  (a) The resolver rollback is not mentioned. The stages run BEFORE the D-015 pre-freeze resolver
      (`prefreeze_with_final_fill`, final_payload.py:378-409). That resolver renames compound rows after the stage
      (H+ -> Hydrogen Ion). If it refuses with PrefreezeResolutionError, ALL stages' changes for the pathway are
      rolled back together, not just the offending stage's, and this is recorded only as
      `output_stages_rolled_back_after_resolver_error`.
      Failure scenario: OQ-40 adds a compound row "ATP" with CHEBI:30616 next to a paper row "adenosine triphosphate"
      that carries the same id. The resolver raises PREFREEZE_DUPLICATE_CANONICAL_ROWS. Every anchor on the whole
      pathway is silently dropped from the deliverable: recorded, but not flagged to the author. The author's offline
      tests, which call `apply_output_stages` directly, never see it.
  (b) "The same apply_output_stages runs in the live pipeline ... and on a saved run's final_mapped.json, so the two
      cannot drift" holds for the code but not for the input. Live, the stage sees the payload before the resolver.
      A replay of `final_mapped.json` sees it after the resolver (canonical names, `raw_name`, `synonyms`), and for
      any run made after OQ-40, also after the stage. So a stage must match on ids and synonyms, never on the raw
      name, and its idempotence on its own output is what makes a replay valid. Say so.
  (c) How a test registers a stage is not stated. The working pattern, which the seam's own tests use, is
      `monkeypatch.setattr(final_payload_stages, "STAGES", [...])`, because `_run` reads the module global at call
      time. `STAGES.append(...)` or `STAGES[:] = ...` inside a test leaks into every later test in the process,
      including the golden-seam files. Also state: once a stage is registered at import, every existing test that
      reaches `maybe_apply_final_id_fill` runs it with `cache=None`, which means the on-disk
      `<tree>/clean_model_cache`. That cache is the one the OQ-40 brief says its replay fills.
  Fix: one paragraph in the docstring covering (a) to (c). No code change.

  [should-fix, orchestrator: OQ-40 brief vs the ctx contract] docs/output_quality/briefs/OQ-40-rhea-anchoring.md:73-75
  and :97 contradict final_payload_stages.py:11-25.
  - The brief says "if ctx['chat_fn'] is present, ask the model ... No chat_fn: not anchored". The docstring says
    chat_fn None means "use the real client", and the live path always passes None.
  - The brief reads `ctx["offline"]` as "cached answers only" (no network). The docstring now defines it, correctly
    and matching the gate, as "no LLM call" only. Network refusal is signalled by the fetcher.
  Failure scenario: OQ-40 follows the brief. Live, chat_fn is None, so a reaction with two Rhea candidates is never
  anchored. The kit injects a deterministic chat_fn, so the same reaction is anchored in the replay. Kit and live
  disagree on exactly the reactions the stage exists for.
  Fix: in the OQ-40 brief, say "LLM choice only when `ctx['offline']` is False and
  `final_payload_compartments._llm_gate(ctx['state'], ctx['chat_fn'], ctx['fetcher'])` is None; chat_fn None = real
  client", and "network: use ctx['fetcher']; a refusal or None = cache only".

  [nit] src/t2pw/service/final_payload.py:409 with postpipeline.py:1485-1498: when the final full-restore
  `resolve(payload)` raises, the PrefreezeResolutionError propagates before postpipeline stores the report. So
  `output_stages`, `output_stages_rolled_back_after_resolver_error` and `output_stages_rollback_retry_failed` never
  reach state or disk.
  Failure scenario: a registered stage on a paper whose payload is refused by the resolver even without the stage.
  The run fails exactly as on base (correct), but the leg has no final_payload_fill_report.json, so nothing shows the
  stage ran and was rolled back. My run (B below) shows `output_stages: null` on that path.
  Smallest fix: write `state["final_payload_fill_report"] = report` inside `prefreeze_with_final_fill` right after
  `maybe_apply_final_id_fill`. The dict is mutated in place afterwards, so the stored reference stays current. Or
  catch, store and re-raise around the last `resolve`.

  [nit] tests/test_oq_02_stage_seam.py:117-125: the comment says the baseline is computed "WITHOUT the seam", so that
  "anything the hook did ... outside apply_output_stages (the snapshot, the ctx build) would show as a difference".
  That is false. Only `apply_output_stages` is replaced, so the ctx build and the snapshot branch run in both runs,
  and a hook that mutated the payload while building ctx would pass this test. Review 2's nit is therefore not closed
  by the test.
  Fix: build the baseline with `monkeypatch.setitem(sys.modules, "t2pw.service.final_payload_stages", None)`. The
  hook's first import then raises, and the whole hook body is skipped.
  The real proof is the base-vs-head replay, which I re-ran and which is identical (below).

  [nit] docs/output_quality/results/OQ-02.md:
  - :35 gives the irinotecan SHA as `5167c24405604803`. The evidence (replay_base.json, replay_new_review2.json) and
    my own run both give `5167c244056048db...`.
  - :124 names "Streamlit or AppTest" as engines that reuse one state. The AppTest engine builds a fresh
    `AppTest.from_file` per leg (driver.py:2829), so only the interactive Streamlit session reuses state (see
    "stale key" below).

Round 3 against review 2, item by item (checked against the code, not the RESULT doc):
  1. Reports reach disk: FIXED.
     - Inert with STAGES empty: `_add_common_artifacts` (driver.py:1780-1784) writes the file only if
       `fill["output_stages"]` is truthy or a key starts with `output_stages_`. With STAGES empty, `apply_output_stages`
       returns `{}`, `pre_stages` stays empty, so `stages_changed` is False and no `output_stages_*` key can be
       written.
     - The only other truthy value is the hook's own `{"error": ...}`. Before the call it can only come from
       `state.get` raising, which no engine's state does (a dict, or Streamlit's SessionStateProxy).
     - So no engine gains a file or a changed artifact list. Real data: on all four study runs the head report had
       `output_stages: {}`, and `_add_common_artifacts` added nothing.
     - Valid JSON: `_json_text` (driver.py:506-512) uses `default=_json_default`, falls back to a valid-JSON error
       object if dumping raises, and never raises itself. Tested with bytes, set, Path, an odd object and a circular
       dict.
     - Live paths re-traced on round-3 code:
       - Web: `run_pathway` -> `run_paper` (fresh `state={}`, pathway.py:514) -> `_drive` -> `post_run.run_post_pipeline`
         (state=state) -> `run_post_pipeline_sbml_artifacts` (pop at :545, set at :1496) -> back in `_drive`,
         `driver._add_common_artifacts(at, artifacts, outcome.artifacts)` at :387. This call is unconditional after
         the post-pipeline step, also when it raised, because post_run catches -> `_scrub_server_paths` ->
         `bridge._to_result` -> `runner.write_artifacts(out_dir)` (driver_bridge.py:243). The file becomes a
         `report_paths` download, like reaction_verifier_report.json.
       - Batch service engine: `driver.run_one_pathway` -> `pathway.run_paper(...)[0]`. Same `_drive`; `runner.py:1211`
         writes `outcome.artifacts` into the leg directory.
       - AppTest engine: streamlit_app.py:2711/2735 calls `run_post_pipeline(state=st.session_state)`, and
         driver.py:3041 calls `_add_common_artifacts` after the post-pipeline click, reading `at.session_state` through
         `_ss`.
     - A stage that ran or raised therefore lands in the leg or job directory, except on the nit path above.
     - `test_batch_driver_seam_golden.py` is untouched (empty diff over 2ab0f09a..8df82552 for all four golden
       files) and passes, 2/2.
  2. The stale key: NO real engine can publish a previous run's report.
     - The only reader of `state["final_payload_fill_report"]` is `_add_common_artifacts`, which is driver-only.
     - Every driver engine starts each run with a fresh state: `run_paper` `state={}`, and the AppTest engine a new
       `AppTest.from_file` per `run_one`. Retries call these again.
     - Within one run, the key is set only by that run's own post-pipeline step.
     - The interactive Streamlit session does reuse `st.session_state`, but nothing there reads the key.
     - No fix needed now. If a future engine or UI reads the key from a long-lived state, also pop it beside
       `post_pipeline_artifacts` at extraction.py:1071.
  3. Rollback trigger: FIXED, both directions verified on real biotin data (my script, below).
     - No-op stage + a resolver that renames a compound in place and then always raises: 2 resolver calls, no
       `output_stages_*` key, same exception. The final payload SHA is identical to base and to head with STAGES empty
       (9a559ceb...).
     - The same with a resolver that succeeds on call 2: 2 calls, only `restored_after_resolver_error`, as on base.
     - Other direction: a stage that adds a compound + a resolver that mutates in place and refuses while that
       compound is present. Result: 2 calls; the stage's compound is gone; the payload equals fill-only plus exactly
       one resolver rename, so the fill, merge, compartments and locations are kept; `{"add": {"added": 1}}` and
       `output_stages_rolled_back_after_resolver_error` are recorded, and that report reaches the artifact as valid
       JSON.
     - The removed assertion (payload == input after a raise) was WRONG; it did not expose a defect. After a resolver
       that mutates and then raises twice, base leaves the payload as the restored snapshot plus the second call's
       rename. Head does exactly the same (same SHA), and flag-off leaves the first call's rename. The half-resolved
       payload is a pre-existing property of `run_prefreeze_resolution`: canonicalizers run in place, and the comment
       at postpipeline.py:1480, "leaving the payload untouched", is stale. It is harmless, because the exception
       propagates out of `run_post_pipeline_sbml_artifacts` and the payload is a local
       `json.loads(...)` (:1462) that no consumer sees.
     - The new test `test_a_resolver_that_mutates_then_raises...` fails on the round-2 code (3 calls; rollback key
       present), so it tests the fix.
  4. `offline` == the gate: FIXED.
     - Code: `_env_budget() == 0 or (chat_fn is None and curator in _TRUE)`, reusing `_env_budget` and `_TRUE`.
     - I enumerated 98 combinations against `_llm_gate({}, chat, fetcher) in {offline_switch, offline_curator}`:
       budget unset/"0"/"0.0"/"5"/"-1"/"abc"/"nan" x curator unset/"1"/"TRUE"/"y"/"0"/"no"/"" x chat_fn None/injected.
       0 disagreements.
     - The docstring now says the deadline and network gates come from `_llm_gate` itself.
  5. Nits:
     - RESULT doc lines corrected (except the two above).
     - Docstring now states the T2PW_FINAL_PAYLOAD dependency (:30-33).
     - Byte-identity test reworked, but still weak (nit above).
     - Duplicate persist case replaced by distinct tests.
  6. API: `STAGES`, `apply_output_stages(payload, ctx=None)`, `output_stages_enabled()`, `non_idempotent_stages` and the
     ctx key set (fetcher, cache, today, paper_text, chat_fn, offline, state, organism) are unchanged from round 2.
     Only `offline`'s value changed.

Checked and found sound:
  Boundary: the round-3 code touches final_payload.py, final_payload_stages.py, postpipeline.py (the pop at :541-547
    and the set at :1492-1498), and only `_add_common_artifacts` in driver.py (+7 lines). Tests: only
    tests/test_oq_02_*.py. No golden-seam or existing test edited. No cache, secret or `*quarantine_report.json`.
    Code and docs are in separate commits.
  Inert with STAGES empty, re-verified myself (scratch C:/t/vis-runs/scratch/oq/review3-OQ-02/check.py, output
    check_out.json, bounded run, 0 survivors). Base 2ab0f09a final_payload.py (via git show) against head, on the
    biotin, irinotecan, urea_cycle and artemisinin final_mapped.json, offline:
    - `maybe_apply_final_id_fill` and `prefreeze_with_final_fill` (accepting resolver) give identical SHA-256 on all
      four: 0f121aef523ac5b4, 5167c244056048db, ba048f4ddee84bc7, 71f40a4eb1290bc5. These match the implementer's
      evidence.
    - The fill changed every payload, so the comparison is not vacuous.
    - The only report difference is `output_stages: {}`, which writes no artifact.
  Docstring as a contract (apart from finding 1):
    - ctx keys, with None = default for cache/today/chat_fn and absent = None.
    - The fetcher may be spent or refusing.
    - When stages run live: T2PW_FINAL_PAYLOAD and T2PW_OUTPUT_STAGES both on, last step of the fill, after L8.
    - Fail-open per stage with restore and `{"error"}`; where the report lands; idempotence via
      `non_idempotent_stages` (list-level and per-stage).
  Test runner, log C:/t/vis-runs/logs/oq/OQ-02-f3.log, HEAD 8df82552, clean status:
    - f1 504 passed; persist 11; c052 13.
    - Golden g1 2, g2 8, g3 4, g4 24 (baseline 2/8/4/24).
    - Equivalence e1 8, e2 14, e3 6 (baseline 8/14/6).
    - Pins 283 passed.
    - Fatal ruff: all checks passed.
    - Every EXIT 0, BW_EXIT=0, FINAL SURVIVING COUNT 0.

Not checked:
  SMOKE (511): not in this runner's set; the merge run must cover it.
  No live pipeline run and no LLM call (not allowed). The live ctx values, the state lifetime per engine and the
    artifact flow were established by reading pathway.py, post_run.py, driver.py, driver_bridge.py, runner.py and
    streamlit_app.py, plus `_add_common_artifacts` on real report dicts, not through a real AppTest leg with a
    registered stage.
  The web job page rendering a new `final_payload_fill_report.json` download: only read (views.py takes report_paths
    keys through `_SAFE_KEY`), not rendered.
