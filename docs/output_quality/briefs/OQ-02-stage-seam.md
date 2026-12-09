# OQ-02 (Sonnet): one seam for the new payload stages

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Then `docs/output_quality/PLAN.md` section 5.
Worktree `C:/t/oq/OQ-02`, branch `oq/OQ-02-stage-seam`. Scratch `C:/t/vis-runs/scratch/oq/OQ-02/`.
This task is small and it blocks OQ-40. Aim to report within 45 minutes.

## Why

Four later tasks each add a step that improves the payload after identifier mapping: anchoring reactions to Rhea,
consolidating duplicates, closing compartment gaps, resolving states. Each of those must run in two situations with
the same code:

- in the live pipeline, before the freeze;
- on a saved run's `final_mapped.json`, so a night's work can be checked in minutes with no LLM.

Without one seam, four workers each edit `service/final_payload.py` and the replay drifts from the pipeline.

## What to build

New module `src/t2pw/service/final_payload_stages.py`:

- `STAGES`: an ordered list of `(name, function)`. It starts empty. A stage function takes `(payload, ctx)` and
  returns a report dict. It changes `payload` in place.
- `apply_output_stages(payload, ctx=None) -> dict`: runs the stages in order and returns `{name: report}`.
  - `ctx` is a plain dict the stages may read: `fetcher`, `cache`, `today`, `paper_text`, `chat_fn`, `offline`.
    Any key may be missing; a stage that needs a missing one does nothing and says so in its report.
  - **Fail open per stage.** Copy the payload before each stage. If the stage raises, restore the copy, record
    `{"error": "<type>: <message>"}` for that stage, and continue with the next.
  - Flag `T2PW_OUTPUT_STAGES`: unset or empty is on; `0`, `false`, `no`, `off` turns it off. Mirror
    `final_payload_enabled()` in `service/final_payload.py`. Off returns `{}` and leaves the payload untouched.
- A stage must be idempotent: applying the list twice gives the same payload as applying it once. Provide a helper
  the kit and the tests can call to check that.

One hook in `src/t2pw/service/final_payload.py`, inside `maybe_apply_final_id_fill`, after every existing step of
that function (the id fill, the merge, the compartment estimate, the location assignment, the evidence checks), so the
evidence checks never see database-added participants as unsupported paper claims. Store the result under
`report["output_stages"]`. Build `ctx` from what that function already has (`shared`, `state`, `kw`). Read the
function to its end before you place the hook; it is longer than its first screen.

## Done when

- With `STAGES` empty, a payload passed through `maybe_apply_final_id_fill` is byte-identical to before your change.
  This is what keeps every golden test green; prove it with a test.
- Tests in `tests/test_oq_02_stage_seam.py`: order is kept; a raising stage restores the payload and the next stage
  still runs; the flag turns it off; the idempotence helper catches a non-idempotent toy stage.
- The existing tests that cover `final_payload.py` still pass. Name them in your report so the runner runs them.

## Boundary

`src/t2pw/service/final_payload_stages.py` (new), one hook in `src/t2pw/service/final_payload.py`,
`tests/test_oq_02_*.py`. Nothing else.

## Not yours

Any actual stage. Do not add one "as an example" to `STAGES`.
