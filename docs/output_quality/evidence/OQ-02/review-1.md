VERDICT: CHANGES
Reviewed: oq/OQ-02-stage-seam 2ab0f09a..38e6a899 (code b9cf7f7c, docs 38e6a899)

Findings (most severe first):

  [blocking] src/t2pw/service/final_payload_stages.py:45-62 (`non_idempotent_stages`): the helper checks a different
  property from the one the brief defines. The brief (OQ-02 line 39): "applying the list twice gives the same payload as
  applying it once. Provide a helper ... to check that." The helper runs each stage twice in a row, f(f(x)) == f(x), and
  never runs the list twice. Per-stage idempotence does not imply list idempotence when one stage rewrites what another
  stage reads.
  Failure scenario, which I ran on the real biotin and urea_cycle `final_mapped.json`
  (scratch `C:/t/vis-runs/scratch/oq/review-OQ-02/check_seam.py`, output `out.json`): stage "tag" flags each unflagged
  reaction and appends a mark; stage "rebuild" rebuilds the reaction rows without the private flag. Each stage is
  idempotent on its own. `non_idempotent_stages` returns `[]`, but `apply_output_stages` run twice != run once
  (`list_once_equals_list_twice: false` on both pathways). This is the shape OQ-41 will have (consolidation rebuilds rows
  that OQ-40 anchored). The kit would then certify such a pair as idempotent. Replaying it on a saved
  `final_mapped.json`, which already went through the stages live, would then differ from the live result: the drift
  this seam exists to prevent.
  Fix: make the helper also apply the whole list once and twice on deep copies, using the same per-stage rollback as
  `apply_output_stages`, and return a non-empty result when the two differ. Add a test with exactly this two-stage toy.
  While there: when a stage raises on its second application, keep the first-pass result rather than resetting `work`
  to `before`. `apply_output_stages` keeps that result, so the next stage should see it too.

  [should-fix] src/t2pw/service/final_payload.py:346-349 (ctx) with final_payload_stages.py:8-9 (docstring): in
  production the stages get a ctx that the documented contract tells them to ignore.
  (a) The only live caller (`postpipeline.py:1478`, `prefreeze_with_final_fill(final_export_payload, resolve,
  pathway_context, state)`) passes no kw. So in every live run ctx is `cache=None`, `today=None`, `chat_fn=None`, while
  the tests and the kit inject all three. The docstring says "a stage that needs a missing one does nothing". The rest of
  this layer treats None as "use the default": `clean_model/fill/fill.py:379` builds a default `Cache()`,
  `apply_final_id_fill` defaults `today`, and `final_payload_compartments._llm_gate` treats `chat_fn=None` as the real
  LLM. Failure scenario: an OQ-40 stage written to the docstring ("no cache, skip") anchors in the kit and in its tests,
  and does nothing in every live run.
  (b) `offline` reads only `T2PW_OFFLINE_CURATOR`. It ignores `T2PW_FINAL_PAYLOAD_BUDGET_S=0`, which this module calls
  its OFFLINE SWITCH (`final_payload.py:26-27`; `_llm_gate` returns `offline_switch` for it). Failure scenario: with
  BUDGET_S=0 and the curator variable unset, `ctx["offline"]` is False. A stage that gates its LLM choice on
  `ctx["offline"]` with `chat_fn=None` then makes a paid call under the offline switch.
  (c) ctx carries no job deadline (`state`) and no organism, so an LLM-choosing stage (D-OQ1 allows one) cannot apply
  the `job_deadline` gate that `_llm_gate` applies.
  Fix, inside the boundary: `offline = curator-truthy or fp._env_budget() == 0`; add `state` (or the deadline) and
  `organism` (`fill_meta(...).get("organism")`) to ctx; state in the docstring that None means "use the default" for
  cache/today/chat_fn. Also note that the live `fetcher` is the shared `_Budget` whose 300 s may already be spent by
  the fill, nucleic, compartments and locations steps.

  [should-fix, outside this boundary: for the orchestrator before OQ-40 registers a stage]
  Stage reports and errors are never persisted in production, and one stage can silently undo the whole layer.
  (a) `final_payload_fill_report` (postpipeline.py:1478) is assigned and never read, so `report["output_stages"]`,
  including every recorded stage error, exists only in the tests and the kit.
  (b) `prefreeze_with_final_fill` (final_payload.py:378-389) snapshots the payload BEFORE `maybe_apply_final_id_fill`.
  On `PrefreezeResolutionError` it restores that snapshot, which wipes the id fill, merge, compartments, locations,
  evidence AND all stages. The only record is `restored_after_resolver_error` in that same discarded report.
  Failure scenario: OQ-40 adds a Rhea participant whose ChEBI id matches a paper row under another name. The D-015
  resolver refuses the rename, and that run ships with none of the final-payload work and no trace of why.
  Options: persist the report (into `state` or a run file); on a resolver error, first retry with only the stage changes
  rolled back.

  [nit] docs/output_quality/results/OQ-02.md:21 says "19 cases". The file has 8 test functions plus 2 x 4
  parametrised cases = 16.
  [nit] tests/test_oq_02_stage_seam.py:46 `importlib.reload(fps)` rebinds `STAGES` for the rest of the pytest process.
  Harmless today. If a later task registers a stage from another module (`fps.STAGES.append(...)` at import), this
  reload silently drops it for every test that runs after it.

Checked and found sound:
  Boundary: the code commit touches only final_payload_stages.py (new), one hook in final_payload.py and
    tests/test_oq_02_stage_seam.py. Docs are in a separate commit. No existing test or golden-seam file edited.
  Byte identity with STAGES empty: the hook only reads (`shared`, `kw`, `_paper_kw(state)`, env). On real biotin and
    urea_cycle final_mapped.json, apply_output_stages left the bytes identical and returned {}. The implementer's
    base-tree vs head sha256 on all four pathways match (replay_base.json and replay_new.json).
  `report["output_stages"]` consumers: the only production consumer is the dropped local at postpipeline.py:1478. No
    test asserts the exact key set of a flag-on report (test_final_payload_default_seam.py:88 asserts {} with the flag
    off, unchanged). No fixture serialises or hashes the report.
  Fail open, run on real payloads: a stage that mutates nested reaction lists, pops `entities.compounds`, adds a
    top-level key and raises leaves the payload exactly restored, with the same top-level object (caller's reference
    valid). The next stage runs, and the error is recorded as `KeyError: 'deliberate'`. The restore replaces nested
    objects with copies, so a held nested reference goes stale. No current caller holds one: postpipeline loads
    final_export_payload fresh at 1455, and prefreeze holds only the top level. This matches apply_final_id_fill.
    Deepcopy cost is 4-16 ms per stage pair on the 738 KB urea_cycle payload.
  Flag: `output_stages_enabled()` uses the same expression as `final_payload_enabled()`. Tests cover 4 off and 4 on
    values. Off returns {} with the payload untouched.
  Placement: the hook comes after L6, L7, locations and L8, just before return. The hook test asserts reactions are
    already merged and `final_payload_evidence` is present when the stage runs, so it fails if the hook moves above
    L6 or L8.
  Tests test something: without the hook, the hook test fails on KeyError. Without the restore, the raising-stage test
    fails (payload keeps "extra" and "half done").
  Mechanics: no secret, cache, `*quarantine_report.json`, new dependency, network or LLM call in the diff.
  Runner log C:/t/vis-runs/logs/oq/OQ-02-f1.log, tree head 38e6a899 clean: f1 (stage seam + 16 final_payload/L6/L7/L8/
    service files) 491 passed; golden-seam files batch_driver 2, c011 8, stage8 export 4, quarantine boundary 24
    passed. EXIT 0 for all; BW_EXIT=0, 0 survivors.
  RESULT doc: true on placement, the report's only consumer, the replay evidence and the not-run suites. It discloses
    that the replay ran without -I (RULES section 3 slip, disclosed). It describes the helper accurately as
    per-stage; it does not note that this differs from the brief's list-level definition.

Not checked:
  SMOKE suite: not run by me or by the runner here. The orchestrator's merge run should cover it.
  A live pipeline run with the hook: no LLM calls allowed. The live ctx contents above were established by reading
    postpipeline.py:1478 and the call chain, not by running a live job.
