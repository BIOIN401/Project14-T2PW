VERDICT: APPROVE
Reviewed: oq/OQ-10-transporter-role 2ab0f09a..e56294b5

Findings (most severe first):
  [nit] tests/test_oq_10_transporter_role.py:39-45: the "declared catalyst is still refused" test checks only that the row is
    gone and the fallback count is 0. It does not check that the refusal still lands in `quarantined_process_claims` with
    reason `declared_role_is_not_a_transporter_claim`. Failure scenario: a later edit turns that refusal into a silent
    `continue`. A transporter row with `"role": "catalyst"` would then vanish with no report entry, and this test would still
    pass. One more assert on `result["payload"]["quarantined_process_claims"][0]["reason"]` closes that gap.
  [nit] docs/output_quality/results/OQ-10.md:8: the RESULT doc says the `role or "transporter"` fallbacks at ~10190 and
    ~10325 "never fired". That is true of the `or`. But the ~10190 branch did run before the fix, and on that path a
    roleless transporter that names an existing Unknown-fallback complex was rewritten with `"role": "catalyst"`. It now gets
    `"transporter"`. This is a behaviour change, and the doc does not name it. It is harmless: drawing_model.py:360-369 and
    pwml/ir.py:2482-2529 both ignore a transporter row's role.
  [nit] map_ids.py:9681-9682 (existing code, not changed here): `role_evidence.declared_role` now records "transporter"
    for a row that declared no role. This copies the old enzyme behaviour, which records "catalyst" (biotin BioF,
    final_mapped.json:4574). The audit trail says "declared" for a default value. `role_basis` is still honest. This is
    outside this task's scope and only noted.

Checked and found sound:
- Diff boundary: map_ids.py (the helper plus one call site, 4 lines changed) and the new tests/test_oq_10_transporter_role.py.
  The other three changed files are docs and evidence under docs/output_quality/. No golden-seam or other existing test is
  edited. No cache file or *quarantine_report.json is in the diff. Code and docs are in separate commits.
- Cause confirmed on real data. In the biotin final_mapped.json:6310-6375 there are 4 `quarantined_process_claims` for BioY
  at /processes/transports/0-3/transporters/0, each with `declared_role: "catalyst"`. Their `original_actor` has no `role`.
  merged_payload.json:1086-1203 shows the transporter rows carry only protein and evidence. Of the four study
  final_mapped.json files, only biotin has this reason.
- The fix is general: it matches no pathway, molecule or paper id. The helper keeps `default_role="catalyst"`, so all 6
  map_ids callers and all 5 strict_quarantine.py callers (3103, 3169, 3233, 3279, 3384) behave exactly as before. I checked
  each one: they read reaction slots only (`_rewrite_rows` is called only for reaction modifiers and enzymes at 9198-9206,
  and `_REACTION_ACTOR_SLOTS` is `("enzymes", "modifiers")`). A stated role still wins, and an empty or whitespace role
  falls back to the default.
- Single transporter path: the transport loop in `_apply_pathbank_unknown_enzyme_fallback` (10148), which has one call site
  at 13094, is the only place that reads `transports[].transporters` through this helper or works out their role. The other
  places that read transporters (map_ids 3269, 5875, 9611, 11094; process_normalizer `_rewrite_actor_rows` 2848-2933) never
  write or test a role. process_normalizer `attach_transporters_from_evidence` (3632) adds rows with no role, and the fix
  now covers those too. Every `role or "catalyst"` site the brief names (8915, 8937, 9085, 9955, 10096) is reaction-only,
  so it is right to leave them alone.
- Flow after the role check (10230-10347): an unmapped transporter with no role gets the existing Unknown-backed placeholder
  complex. It carries IDENTITY_PLACEHOLDER, chosen_rule pathbank_unknown_protein_fallback and `role_evidence`. The
  transporter row is appended with `role: "transporter"` and evidence/provenance are kept. The protein row is removed only
  under `allowed_role="transporter"`, and referencing rows are repaired to point at the wrapper. Nothing is invented, and
  this is the same mechanism and labelling the enzymes already use. When the same transporter appears in several
  transports (BioY x4), the complex is reused. The sentinel is protected from removal at 10364.
- A role other than a transporter word is still refused: `_role_evidence` vocabulary at 9676-9691 is unchanged.
- Both deliverables: the payload shape is unchanged apart from the role string on kept transporter rows. The drawing model
  and the PWML IR take the transporter row's name and state but not its role, so the drawing and the SBML stay in agreement.
  BioY now reaches both. Whether it survives later stages without a database id is F8 (OQ-20), as the brief says.
- Each new test was traced against the base function (2ab0f09a). test_helper_default_role_depends_on_context raises
  TypeError on base. test_transporter_without_role_is_kept: on base the role becomes "catalyst", the row is refused, and
  `rows == []` fails the assert. With the fix it follows the same path as the existing
  test_unknown_fallback_wraps_transporter_only_protein. The catalyst-refused test and the enzyme test pass on both trees and
  serve as regression guards. The imported helpers (`_map`, `_payload`, `_transporter_payload`, `_unmapped_result`) do not
  start with `test_`, so importing them does not collect tests twice.
- Expected boundary failure: test_stage2_mapping_boundary.py's `_paper_like_payload` has `"transports": []` and calls with
  `allow_complex_wrapper_creation=False`. The only changed code it runs is the helper with its unchanged default, which
  gives the same output. So the failure ('unresolved enzyme' left in proteins) cannot come from this diff. The implementer's
  base-tree log (oq10-b1.log, HEAD 2ab0f09a with map_ids.py unmodified) shows the same failure.
- Merge locality: the hunks are at 7992-7999 and 10154. `_apply_full_name` (OQ-14) spans 7748-7849, about 140 lines and two
  functions away, so the hunks cannot overlap. `git merge-tree --write-tree oq/integration e56294b5` merges cleanly. No other
  oq/* branch touches map_ids.py yet, and there is no OQ-14 branch to test against.
- RESULT doc: it matches the diff, says honestly that a replay cannot show the fix and that study-pathway counts were not
  measured, and lists no edited tests (none were edited). The caller line numbers it cites are off by about 2; this does
  not matter.

Not checked:
- The runner's report C:/t/vis-runs/logs/oq/OQ-10-f1.log was still empty (0 bytes) after about 8 minutes of waiting, and
  the queue was busy with other jobs. I have no independent pass/fail numbers for EXIT_a-focused, EXIT_b-base-boundary or
  EXIT_a-boundary. The test verdicts above come from reading the code, plus the implementer's own logs (oq10-f1.log: 315
  passed, 1 failed; oq10-b1.log: the same boundary failure on base). The orchestrator should read OQ-10-f1.log before
  merging and confirm that the only failure is the boundary test and that it also fails under b-base-boundary.
- I did not run the new tests myself (prefer reading; no pytest outside the queue).
- No live run, so BioY in the real biotin drawing and SBML is unconfirmed. This code runs before the freeze, so a replay
  cannot show it. OQ-80 covers it, and later loss under F8 belongs to OQ-20.
