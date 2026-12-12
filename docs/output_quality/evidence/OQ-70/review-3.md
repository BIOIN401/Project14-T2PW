VERDICT: APPROVE
Reviewed: oq/OQ-70-sbml 8d4bc9b7..9cc37748 (docs head fd3980a9, docs only). Round 3 delta since review 2 (25fd3ed5): merge 65d3740b,
code commits 6948ea2a, 1505d217, 7753a619, 9cc37748.
Reviewer: fresh independent (Opus), read-only. Formed the view from the diff and my own runs before reading RESULT section 12.
My scripts and outputs: `C:/t/vis-runs/scratch/oq/review-OQ-70b/` (rv3_sbml.py, rv3_drawn.py, rv3_consist.py, rv3_compare.py, rv3_tests.sh,
mutant trees mutA/mutB/mutC; logs rv70b-x.log, rv70b-t.log, rv70b-cmp.json). All through queue.sh / bounded_run, BW_EXIT 0, 0 survivors.

Inputs: the 4 study runs (final_mapped.json + this tree's output stages with the kit's Rhea cache, offline, anchoring on) and the 3 live runs of
2026-12-09 (show1209-out), all exported on the SERVER route (build_big_payload(fm, run_dir=...), so OQ-20 put-back actors are in). The same
staged payloads were drawn by the OQ-60 branch (C:/t/oq/OQ-60 @ 83b9cfda, read only) and exported by the base tree (C:/t/oq/int, code = 8d4bc9b7).

Findings (most severe first):
  [should-fix, merge coordination, not a defect of this diff] src/t2pw/clean_model/export/sbml.py vs oq/OQ-50-one-model (d5d07225):
     `git merge-tree` gives 9 conflict hunks in sbml.py (plus output_checks.py, test_vis30_sbml_export.py, test_vision_checks.py).
     The three that can be resolved wrongly without a conflict marker telling you so:
     (1) `_spref` signature: OQ-70 is `_spref(tag, sp, coef, comp, label)`, OQ-50 calls `_spref("speciesReference", s, ref)` - passing `ref`
         as `coef` crashes on `coef.get` (or, if guarded, writes no coefficient at all);
     (2) OQ-50 iterates `st[key]` as (ref, e) pairs; OQ-70's coefficient join needs the payload slot (`idx` = position in inputs/outputs,
         the Rhea record's `slot`). The merge must carry the original slot through OQ-50's structure, or every db coefficient is lost or,
         worse, joined to the wrong molecule (the `name_at_anchoring` guard catches a wrong molecule, so the failure mode is loss);
     (3) OQ-50 deletes `pick` / `_near`, which OQ-70's `_reg_place` (link-regulator placement) calls; the regulator placement must be
         re-expressed in OQ-50's place model. Also keep both species annotations (OQ-70 `t2pw:dbAdded` / `t2pw:noDatabaseId`, OQ-50
         `t2pw:databaseName`). Note the OQ-50 worktree also has uncommitted edits to sbml.py. Whoever merges second re-runs
         tests/test_oq_70_sbml_completeness.py and the coefficient comparison below.
  [nit] tests/test_vision_checks.py:192-201 / :259-277: the class-e exemption (consistency.py:500) is keyed on (regulator, a catalyst of the
     SBGN step) in PWML's withheld record, which is right, but no test pins the target half. Mutant B (key on the regulator only,
     `any(w[0] == x for w in withheld)`) passes all 145 tests of test_vision_checks / test_oq_00a / test_oq_70. Failure scenario: a later
     edit loosens the key; heme injected as an inhibitor of a non-ALAS2 step would then be excused silently. Fix: in the injected test, also
     insert heme (`hid`) as an SBO:0000020 modifier on the Glycine step and assert `sbgn_regulatory_arc_missing` still fires.
  [nit] put-back transporters carry `t2pw:provenance label="unknown"` (biotin BioY 4 refs, live biotin 3): the recovered Stage-1 row has
     no provenance key; the drawing puts no mark on it. Honest (clean model's own `entity_label`), recorded as RESULT open question 12.
  [nit, boundary] src/t2pw/vision/checks/output_checks.py:414-417 is outside the brief's boundary (kit, OQ-00c). Judged below: keep.

(a) output_checks.py, `t2pw:transporter` read as the catalyst term - JUSTIFIED AND SAFE; do not revert, hand the final form to OQ-00c.
  - Needed: the integration-merged test tests/test_oq_00a_output_checks.py::test_drawing_vs_sbml_passes_when_both_say_the_same fails
    without it (my mutant C, the line reverted: 1 failed, 144 passed). The only consumer of `sbml_facts()["modifiers"]` is the role bucket
    (output_checks.py:500-503); nothing else reads the faked term, so no other check changes.
  - Same reading as OQ-00c (C:/t/oq/OQ-00c @ ca5b795c): OQ-00c keeps the raw term, adds `transporter_marked`, and `_is_catalyst_ref(sbo,
    marked)` = SBO:0000013 or marked -> transporter on a transport, catalyst on a reaction. Identical result for every modifier.
  - Textual conflict (`git merge-tree` HEAD vs oq/OQ-00c-kit-followups): exactly one hunk, this line. Resolution: take OQ-00c's side
    entirely. Keeping OQ-70's side would drop the `transporter_marked` key and OQ-00c's line ~510 would raise KeyError.
(b) consistency.py:496-504, missing SBGN arc excused only by PWML's own withheld record - HONEST.
  - Keyed on (regulator x, a catalyst k of that SBGN process) being in `withheld`, which is built only from
    ir.processes.interactions[].withheld with export_status "withheld"; wrapper and protein share a cluster (_clusters:334-335), so
    heme -| ALAS2 maps onto the "ALAS2 complex" step. Any other missing arc still goes to `sbgn_regulatory_arc_missing`, and the
    exemption is removed from `missing` before the sbgn_report `allowed` slice, so it never consumes an allowance.
  - Fails on weaker code: mutant A (excuse every missing arc) -> test_sbgn_regulatory_arcs_are_compared_with_sbml FAILS. Round-2-style code
    (no exemption) fails the new class-e test (n == 2 heme arcs). Gap: mutant B, see nit above.
  - On real data the exemption fires 0 times on all 7 runs (known.e_sbgn_regulatory_arcs_of_withheld_interactions n = 0); cross_format
    failure classes and counts are identical head vs base on all 7 runs (only set-order noise in example strings).

Checked and found sound (my own runs):
  - Drawn coefficient == SBML stoichiometry. OQ-60 drawing model + its SVG `data-coef` edges vs this branch's SBML, per payload reaction,
    side and molecule, on all 7 runs: 0 coefficient mismatches. SVG edges with a drawn coefficient: urea 34, biotin 6 (two views each),
    others 0; every one equals the SBML value. Drawn-plain vs SBML: either unstated or 1 (Rhea), never another number. The only name
    mismatches are biotin's paper misspellings (`7-keto-8-aminopelarogonic`, `dethibiotin`): the drawing shows the merged name, the SBML the
    row name - base finding, OQ-50's.
  - Per run (species / reactions / transports / compartments; coefficients rhea / unstated; modifiers):
    biotin 23/9/4/5, 11/22, 013 paper 9, 019+transporter 4 (unknown); irinotecan 27/8/6/7, 0/28, 013 paper 12 + inferred 1, 020 paper 14;
    urea 97/25/2/12, 76/46, 013 paper 18 + inferred 8, 459 paper 3 + inferred 2, 020 inferred 1; artemisinin 23/12/0/6, 8/21, 013 paper 13 +
    inferred 2; live biotin 22/6/3/5, 6/17, 013 paper 5 + inferred 2, 019+transporter 3; live irinotecan 20/3/3/10, 0/12, 013 paper 6, 020
    paper 5; live artemisinin 20/10/0/4, 8/18, 013 paper 9 + inferred 5. Paper-stated coefficients and directions: 0 (no OQ-30 field in
    these payloads). Every written coefficient has source paper|rhea with an accession (0 bad); no default 1 anywhere.
  - Inferred actors: SBML inferred catalyst counts equal the drawing's marked catalysis lines (urea 8, artemisinin 2, live biotin 2 incl.
    BioX, live artemisinin 5); irinotecan's inferred CYP3A4 on r_4 is unmarked in the drawing only because the drawing merges r_3/r_4 and
    the paper copy wins (OQ-60 rule). 0 modifiers without t2pw:provenance; 0 `db` labels without accession (nit 5 unreachable, confirmed).
  - Transporters: SBO:0000019 + t2pw:transporter, never SBO:0000013, on real BioY. libsbml (5.21.1): 0 errors on all 7; warnings only
    80501 and 80601 (no 10708, no 10713, no other id).
  - Glyphs: 0 species / 0 reactions without a glyph on all 7. Urea has compartment glyphs for c_liver, c_hepatocyte,
    c_hepatic_stellate_cell (parents of the used compartments, no species of their own) - identical on base, not a regression.
  - No regression vs base: per reaction, the (name, compartment) participant lists are identical head vs base on all 7 runs, and no base
    modifier is lost (transport catalyst -> 019 counted as the same role). Identity/place logic unchanged for existing species; the only
    additions are link-regulator species (irinotecan +4, live irinotecan +4) and the db-added annotations.
  - Review-2 finding 1 closed: no "catalyses or transports" / "(or transporters)" left in code or in any of the 7 SBML files; the model
    notes and t2pw:interactions note say "never on a transport"; new test pins both. Finding 6 closed (RESULT line 28). Nit 5 recorded
    honestly (RESULT 12.2). Finding 2: 0 links onto a transporter on all 7 runs (annotationOnlyBecause reasons seen: "catalyst of no written
    reaction" x2 (BirA -> operon), "no sign" x3); RESULT 12.4 states the options and costs honestly.
  - Merge 65d3740b: the one conflict (test_vision_checks.py) kept the integration s_6 and the open modifier tag; no assertion weakened.
    test_missing_entity_in_one_format_is_flagged now removes heme's species, refs, glyph and entity element and still asserts the class:
    same intent, not weakened.
  - Golden-seam files untouched (not in the diff). No secret, cache, *quarantine_report.json, dependency, network or LLM call.
  - Tests, my run on 9cc37748: the worker's 24-file focused list (covers sbml.py, sbo.py, model.py, consistency.py, output_checks.py):
    517 passed, 1 skipped, 0 survivors - same as the worker's OQ70-f7.
  - RESULT section 12 matches the diff and my numbers (its 12.3 table is anchoring off, mine anchoring on; consistent), and states its rule
    slips (suite2 run once outside the queue; sed -i in scratch).

Not checked: SMOKE / golden-seam / equivalence suite myself (worker's OQ70-s3 log only: 511; 2/8/4/24; 8/14/6; vision 460+1s; web 85);
OQ-30 paper coefficients / directions and OQ-42 inferred transports on real payloads (not merged; hand-made tests only); the PNGs.
Rule slip (mine): one `python.exe -I -c "print(1)"` sanity call outside the wrapper (trivial, no t2pw import); otherwise all runs queued.
