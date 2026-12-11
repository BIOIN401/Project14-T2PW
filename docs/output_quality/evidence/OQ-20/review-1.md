VERDICT: CHANGES
Reviewed: oq/OQ-20-output-rules 6ca7a06f..b48a90a0 (code 711a10e2, 33411754; docs b48a90a0). Review round 1, fresh reviewer.

Findings (most severe first):
  [blocking] src/t2pw/vision/payload.py:295-308 (`_quote`): the role word is read only from the FIRST sentence that names the
    entity. If that sentence carries no role word, the later sentence where the paper does give one is never looked at.
    Failure scenario: the live irinotecan run of 2026-12-09 (the brief's binding evidence run). The first sentence naming OATP1B1
    is the abbreviation list ("CPT-11: Irinotecan; ... OATP1B1: Organic anion transporting polypeptide 1B1; ..."). So OATP1B1
    gets that list as its evidence and role=None. The paper's own "membrane transporters—including P-gp, BCRP, and OATP1B1,
    OATP1B3, OATP2B1—have been implicated ..." is skipped. OQ-60 would then list OATP1B1 as a bare name, not as an
    "implicated transporter". That is exactly what the 2026-12-09 PO direction says must not happen.
    Measured on that run: 4 of 6 carry "transporter". MRP2 is correctly None: the paper names it only in the abbreviation list.
    (The 12-04 irinotecan run hides the bug, because there the Stage-1 `class` fallback supplies "transporter" for OATP1B1 and MRP2.)
    Fix: when the first naming sentence has no role tie, keep scanning. Return the first sentence that has a tie, with its role;
    if none has one, return the first naming sentence with "". Add a test whose paper text has an abbreviation sentence before
    the "transporters—including X" sentence and expects role "transporter" and that second sentence as evidence.
    Check on the live run: P-gp, BCRP, OATP1B1, OATP1B3 and OATP2B1 have role transporter with the "implicated" sentence; MRP2 has none.
  [blocking] src/t2pw/vision/payload.py:364-457 (`recover_for_output`): a third removal path for a protein with no database id
    is not handled, and its protein is then mislabelled. `map_ids` (enzyme_complex_rewrite, map_ids.py:9019-9045) takes a
    protein with no UniProt/DrugBank id off a step's enzyme/modifier list whenever an identified enzyme is also on that step. It
    records this in `final_mapped.quarantined_proteins` with `reason: reaction_enzyme_protein_dropped_no_external_id`,
    `action: dropped_from_reaction_actor_list` and `process: <step name>`.
    Failure scenario: biotin. Stage 1 put BioX on "BioW reaction" and on "pimelic acid to pimeloyl-CoA (BioW)" (four records,
    provenance "inferred", evidence "BioX ... may act as an acyl carrier protein involved in the synthesis of pimeloyl-CoA").
    The output still draws both steps without BioX. `mentioned_not_placed` then lists BioX with reason
    `degree_zero_after_quarantine`, which tells the reader "the paper names it; no step". That is false: it was taken off a
    step by a PathWhiz identity rule. Required behaviour 1 ("kept even without a database identifier: proteins, the steps they
    catalyse") fails for any paper where an unidentified enzyme sits beside an identified one on the same step.
    Fix: for records with `action == dropped_from_reaction_actor_list`, put the actor back on the named step in
    `output_recovered`. Take the actor dict from merged_payload's step of that name, with its own provenance and evidence. Add a
    test. If the product owner does not want an "inferred" attachment drawn, the minimum fix is this: such a protein is not
    listed as "no step"; its `mentioned_not_placed` reason names the step it was dropped from and why. Either way the RESULT doc
    should say which was chosen.
  [should-fix] src/t2pw/vision/payload.py:433-437: the same mislabel happens through a stage outside the boundary.
    urea_cycle: removed_entity_report has "Spermidine synthase" and "Spermine synthase" removed as `enzymes`/`modifiers` for
    `ambiguous_entity_type:protein_complexes+proteins`. They then appear in `mentioned_not_placed` as degree-zero proteins with
    no step. The report already holds the actor-removal entries (bucket enzymes/modifiers). Carry that reason
    ("removed from step: ambiguous entity type") instead of presenting them as never placed. RESULT open question 5 mentions
    this; the entry text does not.
  [should-fix] src/t2pw/vision/payload.py:442-444: 2 of 68 urea_cycle entries have no `evidence` and no note saying a quote was
    not found: "PPARδ" (the paper writes "PPARγ/δ") and "Oxalacetic acid" (the mapped canonical name; the paper says
    "oxaloacetate"). Under RULES ("a labelled gap is correct output") an entry without a quote should say so, for example
    `evidence_note: "no sentence of the paper names it under this name"`. The quote search should also try the found row's
    raw_name/synonyms, not only the report's name.
  [should-fix, outside boundary] src/t2pw/vision/checks/run_checks.py:57: `G._kept` now returns the output payload, so the SBGN
    report is computed on the wrong graph. `cross_format` will also compare an SBML that now legitimately differs from PWML.
    Needs a follow-up task: call `_kept_pwml` there, and add a known class for "kept by the output rules only". RESULT open
    question 7 states this.
  [nit] generate.py:207-213: `no_database_id` is set on proteins only. The recovered biotin "bioDABFWX operon" (a nucleic acid
    with no identifier) is not marked, although the brief says "an entity with no identifier is marked".
  [nit] generate.py:136-150 with view.py:59-101: under the paper-only scope, `output_recovered` rows are merged whatever their
    lineage, so a recovered RAG/other-paper row would bypass the paper-only filter. On the five runs checked, the only
    recovered row (biotin BirA) is `paper_stated`.
  [nit] serve.py:145-146: a stored big_payload.json would never carry the output-only keys. Nothing writes that file today.

Settled points the orchestrator asked about:
  1. PWML is byte-identical base vs head. By reading: the only PWML path the diff touches is `generate.pwml()`. It now passes
     `_pwml_view(v)`, which strips exactly the two keys `build_big_payload` appended to a deep copy, so the exporter gets the old
     dict. `run_pwml_export`, the pipeline freeze, process_normalizer and strict_quarantine are untouched. By a real A/B: `git
     archive` of 6ca7a06f and of b48a90a0 (src + reference + data, so both trees have data/pwc_id_skip.json), run through the
     queue (label rv20-ab, BW_EXIT=0, 0 survivors), same cwd and same script, on biotin, irinotecan, urea_cycle, artemisinin and
     irinotecan-live, default and paper scope. PWML bytes are equal in all 10 cases (biotin refuses identically with
     PWML_IR_DUPLICATE_NAMED_ROW in both). SBGN and KGML bytes are equal too. The implementer's extra `<pwc-id>` on artemisinin
     was their archive missing data/ (writer.py:534 reads data/pwc_id_skip.json through PROJECT_ROOT); with data/ present it
     disappears.
  2. urea_cycle `mentioned_not_placed` = 68: 49 proteins and 19 compounds. Reasons: 45 not_referenced_by_any_surviving_process
     (drop_process_orphan_proteins), 19 unreferenced_after_quarantine and 4 degree_zero_after_quarantine (strict pass). 66 have
     a quote. Most are signalling proteins and metabolites the paper names in passing (IL-6, TGF-β, mTOR, SAM, creatine ...),
     each with the paper's own sentence. None is drawn as a node, none is on a step, no name repeats, and none duplicates a
     placed entity. Nothing is invented: every name comes from the run's own extraction. The exceptions are the two unquoted
     entries and the two synthases above. Whether 68 is too many to show is a product question (RESULT open question 2).
  3. Both removal paths feed `mentioned_not_placed` on the live irinotecan run: the six transporters are in
     final_mapped.quarantined_proteins (drop_process_orphan_proteins, with original_row) and in removed_entity_report
     (degree_zero_after_quarantine), and are deduplicated to six entries. All six have a quote and entity_type protein, and none
     is on a transport (checked in the kept payload). The role word fails for OATP1B1 (blocking finding 1). Reading
     `quarantined_proteins` without editing process_normalizer is sound: `drop_process_orphan_proteins` already records every
     drop with its original row through `_quarantine_protein` (process_normalizer.py:2305). The scout's "records only a count"
     was wrong, and editing it would move the frozen payload.
  4. drawing_model.py:132: one key (`no_database_id`) is added to the pass-through list of entity-record fields. It is an
     entity-level marker that required behaviour 1 needs the drawing to receive. It changes no layout, merge or kind logic.
     Acceptable inside "entity kinds and the wrapper rule".
  5. tests/test_vision_checks.py: only the species id in two text-surgery strings changed (s_7 -> s_6), and the assertions are
     unchanged. I verified this by generating the run39 fixture's SBML with both trees. Base: "s_7 ALAS2 complex" is the
     catalyst. Head: "s_6 ALAS2" is the catalyst (the wrapper is now its protein, one species earlier). This is exactly what
     the wrapper rule forces.
  6. Drawing and SBML: both come from one `kept()` result (generate.py:386-395; `_geometry` uses the same payload).
     - On all five runs, every drawn entity name has an SBML species or a t2pw:entity of that name, and every SBML species is
       drawn.
     - Reaction plus transport counts match the SBML reactions (13, 14, 27, 12, 6), and interactions match t2pw:interaction
       (1, 8, 2, 0, 10).
     - "Unknown" appears 0 times in head SVG and SBML (base SBML had 2 on biotin, urea_cycle and artemisinin).
     - Generated wrappers are gone from the output: biotin 5 -> 0 complexes, artemisinin 8 -> 0, urea_cycle 15 -> 6. The 6
       left are PathBank-named complexes with pathbank_complex_id and no `generated` flag, outside the brief (RESULT open
       question 3).
     - final_mapped is never written, and the PWML bytes are unchanged.

Checked and found sound:
  - Boundary: the 6 changed code/test files are inside it. builder.py changes only the no_database_id flag and the
    `_flag_unknown` sentinel test (a flagged real protein is no longer taken for Unknown). process_normalizer and
    strict_quarantine are not touched. No golden-seam file is edited.
  - Cause: the output path no longer runs the strict_db quarantine; it uses quarantine_and_close(strict_db=False) under the same
    mode. That still removes contradicted rows, out-of-scope rows and empty-sided steps, and also skips
    `_placeholder_unidentified_enzymes` (the source of Unknown). No pathway, molecule or paper names are matched.
  - Research mode was correctly rejected: it applies no quarantine decision at all.
  - Biotin regains "BirA inhibition bioDABFWX operon" (paper_stated lineage, quarantine stage entry removed) in the drawing
    (BirA and operon drawn) and in the SBML (t2pw:interaction plus both as t2pw:entity). BioD, BioF and BirA are marked
    no_database_id.
  - Nothing drawn at base is missing at head except the Unknown placeholder, on all five runs. Irinotecan (both runs) SVG and
    SBML are byte-identical base vs head, since no rule applies to them.
  - Tests: test 1 (BioX survives, no_database_id) fails at base, where `_kept` is strict and BioX is wrapped into the Unknown
    placeholder. Test 5 (the exporter is handed the same payload) fails at base, where there is no `_pwml_view` and the keys
    reach the exporter. Runner reports: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 456+1 skipped, web 85, BW_EXIT=0,
    0 survivors; focused 200 passed, 1 skipped.
  - Mechanics: no secret, cache or `*quarantine_report.json` in the diff. No new dependency, network call or LLM call.
  - RESULT doc numbers match my replay (proteins/complexes, 68/66, 0 -> 6, Unknown 2 -> 0, SBML counts). It does not mention
    the OATP1B1 role miss or the BioX actor-drop path, and its PWML claim was unproved; it is now proved (point 1).

Not checked:
  - The nine older showcase pathways (regression set): not replayed, only the four study runs and the live irinotecan run.
  - The drawings visually (PNG): checked by names and counts, not by eye.
  - Interplay with OQ-30 when extraction itself writes `mentioned_not_placed` into final_mapped: OQ-30 is not merged into
    this base. The shapes are compatible (name, entity_type, relation, evidence).
  - A live pipeline run: none (no LLM allowed). Recovery was checked from saved run folders only.
  - Evidence: C:/t/vis-runs/scratch/oq/review-OQ-20/ (ab.py, ab.sh, ab.log, analyze.py, analyze.out, out-base/, out-head/,
    fx.sh for the fixture check).
