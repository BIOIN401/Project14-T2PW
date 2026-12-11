VERDICT: CHANGES
Reviewed: oq/OQ-20-output-rules 6ca7a06f..5777e09d (code 711a10e2, 33411754, 35200f6b; docs b48a90a0, 5777e09d). Review round 2, fresh reviewer (did not do round 1).

Findings (most severe first):
  [blocking] src/t2pw/vision/payload.py:367-369 (`_quote`, the list tie): `receptors? ... (such as|including)\b[^.;]{0,120}$` accepts any
    text up to 120 characters between "including" and the name, across clauses and verbs. So a word after the list gets the list's role.
    Failure scenario: urea_cycle (after-round2/urea_cycle.json:567-573). The paper says "... can act on HSCs via receptors including p75NTR
    and, through ARG1-mediated pathways, further promote collagen synthesis ...". `mentioned_not_placed` now has collagen (a compound) with
    role "receptor" and role_source "the paper's sentence". The paper does not call collagen a receptor. This is the only new role in round 2
    (urea roles 1 -> 2), and it is wrong. OQ-60 would list collagen as an "implicated receptor": an invented claim with a paper quote attached.
    Fix: count the list tie only when the text between the keyword and the name is list items. That means short items, each separated by
    ",", "and", "or", "/" or a dash, with a parenthesised short form allowed ("breast cancer resistance protein (BCRP)"), and the text right
    before the name must end in such a separator or the keyword itself. Add two tests: a negative one with the collagen sentence (collagen
    gets role ''; p75NTR keeps "receptor"), and the two irinotecan sentences, which must keep "transporter" for P-gp, BCRP, OATP1B1, OATP1B3
    and OATP2B1. Re-run the replay: urea collagen role '' and p75NTR "receptor"; irinotecan and irinotecan-live unchanged.
  [should-fix] The "inferred" label on the put-back BioX reaches neither deliverable, so the condition the main orchestrator set is not met.
    The kept payload has it: the step "pimelic acid to pimeloyl-CoA (BioW)" carries BioX with `provenance: "inferred"`, confidence 0.7 and the
    paper's "may act as an acyl carrier protein" sentence (checked, default and paper scope). After that the label is lost:
    - Drawing: the drawing model and render have no actor-level provenance at all. The SVG draws BioX as `class="n protein"`, exactly like BioW.
    - SBML (C:/t/vis-runs/scratch/oq/OQ-20/replay/after2/biotin.sbml:563-640): `<modifierSpeciesReference species="s_13_cytoplasm"
      sboTerm="SBO:0000013"/>` has no label. The species annotation says `label="paper"` (the name's label), and the reaction says
      `t2pw:provenance label="paper"`. Only the hedge inside the evidence note ("may act") hints at it.
    This gap is not new: no actor's provenance was ever exported. But OQ-20 is what now adds an inferred actor to the output. The fix files
    (`clean_model/export/sbml.py`, `diagram/render.py`, the drawing model's actor records) are outside this brief's boundary. Options:
    (a) widen the boundary by one line each: an SBML modifier `t2pw:provenance label=<actor provenance>`, and the drawing model passing the
    actor's provenance through. (b) Accept and open a follow-up (OQ-60/70 plus the SBML exporter) before the drawing ships. Either way the
    RESULT doc must stop implying that the label reaches the output ("provenance inferred ... drawing and SBML agree", RESULT:106).
  [should-fix] The SBML now contradicts itself. src/t2pw/clean_model/builder.py:224-247 (`_removed`, unchanged) still copies every entry of
    `quarantined_proteins` and removed_entity_report.json into `t2pw:omissions`, even for rows OQ-20 put back. Failure scenario: biotin
    SBML lines 49-52, 59, 61-62, 64-65. It lists BioX as omitted 6 times (4x reaction_enzyme_protein_dropped_no_external_id, degree_zero,
    location), and BirA and the bioDABFWX operon as removed, while BioX is a species and a modifier of r_1, and BirA/operon are the file's
    one t2pw:interaction. Before OQ-20 those notes were true. Fix: skip an omission whose name is an entity of the model being written. That
    is either a builder filter (outside the builder boundary: needs a ruling), or `_kept` dropping the `quarantined_proteins` entries it undid
    (that covers only the payload half; removed_entity_report.json is read from run_dir).
  [should-fix] src/t2pw/vision/payload.py:490-511: biotin's BioY is listed as `degree_zero_after_quarantine` ("no step"), but the paper puts
    it on biotin import ("biotin can be transported by the ECF-type transporter BioY"). It was taken off all 4 transports (merged_payload
    has BioY as transporter of "BioY-mediated biotin import" etc.) by `final_mapped.quarantined_process_claims`, action
    quarantined_from_process_actors, reason declared_role_is_not_a_transporter_claim. That is a PathWhiz role-claim rule. The output draws
    4 transports with no transporter. Under the PO direction of 2026-12-09, a `mentioned_not_placed` entry means "named, assigned to no
    step", so this entry tells the reader something false. This is round-1 should-fix 1 again, through a fourth record that
    `recover_for_output` does not read. Minimum fix: read `quarantined_process_claims` like `actor_removed` and say "removed from transport
    '<name>': declared role is not a transporter claim". Putting it back (as decided for BioX) is a PO question: RESULT open question 5 names
    it but does not ask it.
  [should-fix] tests/test_oq_20_output_rules.py:205-225: the only real-data actor put-back (biotin BioX) runs through the inputs/outputs
    fallback (recover_for_output:437-438). The base step is "pimelic acid to pimeloyl-CoA (BioW)", but merged_payload has BioX only on "BioW
    reaction". The tests cover only the same-name match and the "no step row" miss. No test covers (1) the fallback match by same
    inputs/outputs, or (2) the `len(found) > 1` refusal (two different actor dicts, so it is not attached and is listed). Add both.
  [nit] src/t2pw/vision/generate.py:71 (`_paper_recovered`) with :89-94 (`_merge_recovered`): `need` keeps an actor's entity row whether or
    not its step survives the scope. `recover_for_output` already counted the actor as "used". So when the step is pruned (or when two rows
    share its name in a wider view, and `len(rows) != 1` skips it), the entity is pruned unreferenced and is listed nowhere. That is a silent
    loss in an edge case. It does not happen on the five runs.
  [nit] RESULT doc: line 24 still describes the old role rule ("only when it directly precedes the name"). Round 2 does not mention the new
    collagen role. "Changed tests: none of the existing tests" (line 117) is true for round 2 only; the test_vision_checks.py edit from round 1
    is listed above it.
  [beside the task, not OQ-20] biotin final_mapped maps "biotin" to "glycogen": the BioB product and all 4 transport cargos are "glycogen"
    (FM steps, SBML species "glycogen" x3). This is a mapping defect upstream of this branch, and it should have its own task if it is not
    already tracked.

Checked and found sound:
  - Round-1 findings: (1) `_quote` now returns the first sentence with a tie (live irinotecan: P-gp, BCRP, OATP1B1/1B3/2B1 have
    "transporter", MRP2 none); (2) the actor-drop path is handled; (3) the urea synthases read "removed from step '... reaction': ambiguous
    entity type"; (4) the 2 unquoted urea entries carry `evidence_note`; (5) the operon is marked no_database_id (payload and builder);
    (6) `_paper_recovered` filters recovered steps by a paper record. All verified on after-round2 evidence and in code.
  - BioX belongs on the step it is put on. Paper: "pimelic acid is converted to pimeloyl-CoA by BioW ... BioX may also act as an acyl
    carrier protein involved in the synthesis of pimeloyl-CoA". The step is chosen by map_ids' own drop record (`process` = "pimelic acid
    to pimeloyl-CoA (BioW)", unique by name in the output payload). The merged lookup (same name, else same inputs/outputs, reactions only,
    exactly one distinct actor dict) only supplies the dict, so it cannot move an actor to another step. The records for "BioW reaction"
    (not in the output) are listed and then de-duplicated away, because BioX is placed. The actor dict, evidence and provenance are
    Stage-1's own; nothing is invented. Mirroring it into `modifiers` with role "catalyst" matches how BioW is carried.
  - Drawing and SBML still come from one `kept()` result. BioX is drawn and is an SBML modifier on the same step.
  - PWML byte identity for the new head, by reading. The round-2 code (`_paper_recovered`, actor merge, `recover_for_output` additions)
    touches only the output-only keys. `_paper_recovered` returns v with only `output_recovered` replaced, and `pwml()` hands the exporter
    `_pwml_view(v)`, which strips both keys. So the exporter gets the same dict as at base, and round 1's 10-case A/B holds. SBGN/KGML stay
    on `_kept_pwml`. No A/B was re-run.
  - Boundary: changed code files are generate.py, payload.py, drawing_model.py (one pass-through key), builder.py (flag rule only),
    tests/test_oq_20_output_rules.py, and tests/test_vision_checks.py (s_7 -> s_6 species id in two text-surgery strings, assertions
    unchanged, caused by the wrapper rule, listed in RESULT). No golden-seam file is edited. process_normalizer and strict_quarantine are not
    touched.
  - Cause: the output path runs quarantine_and_close(strict_db=False), which relaxes only the protein identity/species rules and the
    Unknown wrapping, plus a merge-back from run files. No pathway, molecule or paper name is matched.
  - `mentioned_not_placed` is not drawn and not in the SBML (0 mentions in biotin svg/sbml): this is OQ-60's.
  - Mechanics: no secret, cache or `*quarantine_report.json` in the diff. No new dependency, no network call, no LLM call.
  - Tests: worker log tests_t3_round2.log on 35200f6b: oq20 11, vision 456+1 skipped, clean 94+1, normalizer 101, golden 2/8/4/24,
    BW_EXIT=0, 0 survivors. Independent runner C:/t/vis-runs/logs/oq/OQ-20-s4.log on 5777e09d: SMOKE 511, golden 2/8/4/24, equivalence
    run 8 / app 14 / default 6, vision 456+1 skipped, web 85, FINAL SURVIVING 0, BW_EXIT=0.

Not checked:
  - Focused runner log OQ-20-f2.log: runner pending (the file did not exist when this review closed). The focused oq20 counts above are the
    worker's, on 35200f6b; 5777e09d adds docs only.
  - No PWML A/B re-run on the new head: by reading only, as allowed.
  - The nine older showcase pathways: not replayed. The drawings were checked by SVG text and names, not by eye.
  - Whether some other urea_cycle or artemisinin `mentioned_not_placed` entries (68 / 8) were also taken off a step by a rule this code
    does not read: I checked biotin's process claims only.
  - Evidence: C:/t/vis-runs/scratch/oq/review-OQ-20-r2/ (biox.py/.out, bioy.py), plus the worker's replay outputs in
    C:/t/vis-runs/scratch/oq/OQ-20/replay/after2/.
