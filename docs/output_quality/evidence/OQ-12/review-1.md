VERDICT: CHANGES
Reviewed: oq/OQ-12-state-defaults ab1d9130..0fae29f4 (code 044a46fa)

The audit change itself is sound and does what the brief asks. The diff stops the wrong defaults by a general rule,
not by names from the study pathways. It never changes a stated location. It marks the defaults the audit writes and
the ones the gap resolver writes. The `ir.py` change outside the boundary is needed and does not change the PWML
export (ruling A). Two things block the merge: a side effect in the gap resolver that this change causes, and the
three equivalence files that now fail.

Findings (most severe first):

  [blocking] src/t2pw/curation/gap_resolver.py:1303 (`_collect_stage3_issues`, unchanged line, newly reached):
    A state that has a tissue or a cell type but no location is now flagged `biological_state_missing_subcellular_location`.
    This adds LLM calls the base did not make, can bring an unmarked guessed location, and keeps the audit loop running.
    - The audit no longer writes "cell" on such states, so the flag fires.
    - The gap planner's prompt changes.
    - The enrichment agent (`_run_enrichment_agent`, up to 15 tool rounds) is now called. In production it is called
      only when there are agent issues (qa_report is None), so this is a new call.
    - The agent is told "Required fields must be filled from tool-backed evidence". It can propose
      `add /biological_states/i/subcellular_location <X>`, and apply_patch_with_policy accepts an add on that path
      at confidence 0.70. The result is an LLM-chosen place with no marker and only an `audit_repair` lineage entry.
    - The planner's op for the state ends "skipped / issue_not_found", because entity_by_key has no states.
      `postpipeline._actionable_gap_issue_count` counts "skipped", so `actionable_issues_remain` stays true. The loop
      then runs another full round (3 LLM audit candidates plus gap) while time remains.
    Failure scenario, measured on the recorded sour-taste run, at head `0fae29f4`: the cell-type-only state
    "type III taste cell" gives 11 replay misses. These are:
      - round 1: the planner (its request now holds a biological_state issue), the candidate selector, 3 repeated
        hmdb `ATP` lookups, and a new enrichment-agent call;
      - round 2: 3 audit calls, the planner and the enrichment agent.
    On the four study runs, read from the saved round summaries and the code (not run):
      - irinotecan: 6 states. The base made no enrichment-agent call there and stopped after round 1 with
        "clean_no_actionable_issues". Now the agent is called and a second round follows if the 240 s budget allows.
      - artemisinin: 2 states are added to an agent call that already happens (6 species issues).
      - urea_cycle: 3 states. Its saved gap round did no work (summary {}), so the effect there is probably none.
      - biotin: 0 states.
    Fix (one line, needs the orchestrator to grant one line of gap_resolver.py beyond "the marker only"):
      `needs_subcellular_location = not any(_canonical(str(state.get(k) or "")) for k in ("subcellular_location", "tissue", "cell_type"))`
      plus a test in tests/test_oq_12_*.py: a tissue-only state yields no stage-3 issue.
    I checked it: the same replay with only this line changed has 3 misses instead of 11 (V1 below). The round-1
    planner, the candidate selector, both enrichment calls, the round-2 planner and all 3 http lookups are then hits.

  [blocking, not fixable in code] Equivalence files: e1 1 failed, e2 5 failed, e3 2 failed. All three read one
    fixture, tests/fixtures/equivalence/sour_taste_v2_strict.json.gz.
    - Facts (my replays of the app arm, logs in C:/t/vis-runs/scratch/oq/review-OQ-12/):
      - V0, head: 11 misses (listed above). PWML a10ae92d… against recorded 101e1eb9….
      - V1, head plus the one-line fix: 3 misses, the three round-2 audit calls (keys 17139d9c, b50ef06b, e04c69fc).
        PWML 1d847e01….
      - V2, V1 with base ir.py: 3 misses. PWML 17935367…. The state "type III taste cell" is missing from the
        canonical payload: quarantine omitted it (ruling A).
    - The 3 remaining misses come from the brief's required behaviour itself. The round-2 audit prompt embeds the whole
      round-1 settled payload (`_build_llm_prompt`, `payload_for_prompt`). In that payload "type III taste cell" no
      longer carries "cell", and "5-HT3A-expressing gustatory nerve fiber" carries the marker. Any correct
      implementation changes those bytes. So no change keeps the task's behaviour and leaves the recorded requests and
      PWML bytes unchanged.
    - The PWML bytes differ only because of the misses, not because the export changed. I built the IR with head
      ir.py from the recorded canonical payload and from the same payload in OQ-12 shape (that state's "cell" removed,
      the marker added): both give IR 9e0a5990ec902383. Base ir.py on the recorded payload also gives 9e0a5990….
      Once the round-2 and round-3 LLM audits are not replayed, the payload diverges (for example the replay keeps
      "type III taste cell" lower-case; the recorded run's later rounds renamed it).
    - What a re-record needs:
      - land the gap_resolver fix first;
      - get the product owner's approval for the live cost (19 LLM, 56 http and 98 db asks at the last recording);
      - re-record with `tests/equivalence/harness.py record` (segments, through the queue, 1800 s audit timeout);
      - re-run e1, e2 and e3.
      Nobody ran the second fixture (test_equivalence_second_fixture.py, farnesol); it must be run too.
      The test files are not to be edited.

  [should-fix] src/t2pw/curation/audit_json_llm.py:1186-1199: brief item 1 asks that a place taken from the state's
    name be "labelled as taken from its name". The label exists only as the patch op's `source: "state_name"` in
    audit_patch.json. The payload row gets the generic `audit_repair` lineage entry, so OQ-50, OQ-60 and OQ-70 cannot
    see it. Failure scenario: irinotecan "blood state" gains `tissue: "blood"`, and nothing on the row in
    final_mapped.json says that the tissue came from its name. Fix: write a row field in the same op batch (for example
    `place_from_state_name: "tissue"`), document it next to the marker, and add a test.

  [nit] audit_json_llm.py:1211-1221: the marker is a second op. `_rows_written_by_op` stamps the row again, so every
    defaulted state now carries two identical `audit_repair` lineage entries.

  [nit] The marker does not mean the value is "cell". LLM audit ops are appended after the deterministic ones
    (audit_payload:1532-1537). An LLM `add .../subcellular_location "cytosol"` on the same state in the same batch
    replaces "cell" and leaves the marker `true`. The RESULT doc's definition ("is a default the pipeline wrote
    ('cell')") should read "not stated by the paper". Readers must not assume the value is "cell".

  [nit] tests/test_gap_resolver_lineage.py:384-386: the docstring "With lineage stripped the resolved payload is
    byte-identical to what base produces" is now false.

  [nit] RESULT doc (docs/output_quality/results/OQ-12.md):
    - it says "10 tests"; the file has 9 (the runner ran 9);
    - it does not say the equivalence files were not run;
    - Open question 2 leaves out the extra round and the replay breakage;
    - "PWML export ... exactly as before" is shown only on a replay of saved final payloads (point 4).

Ruling A (`src/t2pw/pwml/ir.py`, outside the boundary): APPROVE the change; the orchestrator should grant it after the fact.
  - It is necessary. Without it, the strict-quarantine IR gate (`strict_quarantine._downstream_gate_errors` ->
    `build_pwml_ir`; ORCH-788 `_row_failures`) omits every state that has a tissue or cell type but no location.
    Measured: V2 dropped "type III taste cell" from the canonical payload, and base ir.py on the reshaped payload
    reports `biological_state_missing_subcellular_location`.
  - It is harmless. It works on a copy (`{**state, ...}`); my check and the new test both assert the payload is
    unchanged. It applies only when no location key is set and a tissue or cell type is.
  - It does not change the export of any base-produced payload. Such a payload never has a tissue- or cell-type-only
    state without a location (the base audit gave all of them "cell"). It also gives the new payload shape the same
    IR as the old one (same digest above).
  - irpins: the same 6 failing ids as the `b-rest` section of OQ-11-f1.log (tree 3dd2a394, which is ab1d9130 plus
    OQ-10's map_ids). Every "actual" digest is identical; only memory addresses and the tree path differ. So this
    diff moved none of them.
  - No extracted twin: `_states_with_export_location`, `raw_states_for_components`,
    `_hydrate_component_rows_from_biological_states` and the state loop exist only in ir.py
    (compound_resolution.py copies other leaf helpers).
  - What reaches it: the PWML export (writer.py, postpipeline.py, streamlit_app.py) and the quarantine gate. It
    reaches the drawing and the SBML only through the gate, which keeps their states. vision/drawing_model.py and
    clean_model/export/sbml.py do not call build_pwml_ir.

Ruling B (marker on `__auto_state__`): (b), the name as the default signal, for now. (a) needs a golden-seam edit, and
  that file may not be edited in this track. (c) changes the freeze hash's coverage for every payload and is a seam
  change larger than this task.
  The name is not reliable everywhere, so the rule for later tasks must be exact:
  - A location is a default when `subcellular_location_is_default is True`, OR the name is exactly `__auto_state__`,
    OR (old saved runs) the location is "cell" and the lineage includes `audit_repair`.
  - Never treat `AutoState_*` as a default by its name. The gap resolver also creates AutoState_ rows on
    database-grounded locations (origin `database_grounded`), and those correctly carry no marker.
    `final_payload_merge.is_placeholder` matches both names, so it must not be reused for this.
  - L6 (`final_payload_merge._merge_states`) merges placeholders into stated states. Their references are repointed
    with `compartment_source: "estimated"` and the `__auto_state__` row disappears.
  - A marker-true row is NOT a placeholder for L6 or for L7 (`final_payload_compartments`, which treats only
    placeholder names as "no stated compartment"). When a marked row merges into a stated one, the default is lost.
    OQ-50 must make L6 and L7 treat marker-true rows like placeholders.
  - L6 keys a state with no location by its name (`_state_loc(s) or s.get("name")`). Tissue-only states now fall
    under that, so OQ-50 must re-check which tissue states merge.
  - L7's switched-off GENERAL_STATE_FALLBACK would rename `__auto_state__` to "<organism> <location>". Whoever
    switches it on must write the marker.
  - The LLM audit can `replace` the location of `__auto_state__` (threshold 0.88). After that its name still says
    "default" but the value is the LLM's.
  - OQ-60 (drawing) and OQ-70 (SBML) must both show a marked place as "not stated", and show it the same way in
    both outputs.
  The marker that is written survives the pipeline. The audit and the gap resolver write the same literal (constant
  plus a source check in the test). BiologicalStateModel is `extra="allow"`; `_clean_biological_states` runs only in
  Stage 1. In my V0 replay the canonical (frozen) payload still holds `subcellular_location_is_default: true` on
  "5-HT3A-expressing gustatory nerve fiber". The marker goes stale only by the same-batch LLM replace above. No later
  stage writes a paper location onto a marked row: transport_sides.py adds new rows only, and
  `_ensure_biological_state` reuses rows as they are.

Ruling C (tests/test_gap_resolver_lineage.py): ACCEPT. It is the only existing test the diff changes (+1 line). The new
  value is exactly the intended behaviour: the gap resolver's synthesised `AutoState_pseudomonas_putidacell` comes from
  the "cell" fallback, origin `inferred`, and now carries the marker. The test name still holds (which gaps are
  detected and how they resolve is unchanged). Its docstring's byte-identical claim does not (nit above).

Checked and found sound:
- Cause, not symptom: the name rule matches against the payload's own `entities.subcellular_locations` and
  `entities.tissues`. There is no hard-coded list and no pathway, molecule or paper name. Matching is exact equality
  after `_normalize_name` (casefold, punctuation dropped, trailing " state" removed), so there are no substring hits:
  - "cell wall state" matches only a listed "cell wall";
  - "blood-brain barrier" becomes "bloodbrain barrier", which never equals "blood";
  - "plasma membrane" does not equal "plasma";
  - "serum albumin state" matches nothing.
  Variants are missed ("extracellular" against a listed "extracellular space"), and a missed variant falls back to
  the marked default, which is safe.
- A stated location is never changed: the `if not subcell` guard, plus a test. A tissue is added only to a state that
  has none.
- A state that says nothing still gets "cell" plus the marker (test; replay V0 "5-HT3A…"). No downstream reader of a
  state's `subcellular_location` indexes or lower-cases it unguarded (grep of pipeline/, pwml/, vision/,
  clean_model/, service/, sbml/).
- Drawing and SBML: `vision/locations.py` treats "cell" as generic, so the place of a tissue-only or cell-type-only
  state is unchanged. Only "blood state" (now the place "blood") and biotin's "extracellular" move, and both moves
  are corrections.
- Point 5, the tests fail on base:
  - test_tissue_only_state_gets_no_cell: base emits the "cell" op, so `ops == []` fails;
  - test_state_named_extracellular…: base gives "cell";
  - test_state_saying_nothing…: base emits one op, not two;
  - test_pwml_export_path…: base ir.py gives "liver state" no location key.
- Runner log `C:/t/vis-runs/logs/oq/OQ-12-r1.log` is complete (BW_EXIT=0):
  - new 9, lineage 14, focused1 399, g1..g4 2/8/4/24, c052 13: all passed; ruff clean;
  - irpins: 6 failed, the same as base (ruling A);
  - e1, e2, e3 failed (finding 2).
- Point 4, `before_after.py`: "before" is the saved final_mapped.json, made by the 12-04 tree, whose audit default is
  the base's. "after" strips only the audit-defaulted states (their location and their whole lineage) and applies the
  real `_deterministic_audit` location ops. It does not re-run later audit rounds, the gap resolver or enrichment,
  quarantine inside the pipeline, mapping, L6/L7, the drawing or the SBML. That is exactly where the regressions
  above live: new LLM calls, an extra round, payload drift. Its biotin IR comparison proves nothing, because the IR
  refuses in both runs. Irinotecan's IR change ("blood state" gains `tissue_key`) is real and comes from the paper's
  own state name.
- Point 6: running test scripts as `queue.sh … -- bash <script>` is the standard pattern; no other slip seen.

Not checked:
- No live or LLM run. The irinotecan "extra round" depends on wall time, and the enrichment agent's actual patches
  were not measured.
- test_equivalence_second_fixture.py (farnesol) and SMOKE on 0fae29f4 were not run by anyone.
- The effect of L6 keying tissue-only states by name was not measured.
- Reviewer slip: one read-only Bash command used `cd` (listing gap reports in the study run directories), against
  the brief's mechanics; nothing was written.
- Scratch, all under C:/t/vis-runs/scratch/oq/review-OQ-12/:
  - replays.sh, replays.log, replay_V0/V1/V2.json;
  - ir_check.py, ir_check.sh;
  - base_brest.txt, head_irpins.txt;
  - fixture_dump.txt.
