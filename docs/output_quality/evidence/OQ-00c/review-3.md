VERDICT: CHANGES
Reviewed: oq/OQ-00c-kit-followups ca5b795c..e0b6af91 (code 48173c80 output_checks.py +24/-10 and tests; 63076c7c layout_metrics.py 1 line and
  1 test; e0b6af91 docs). score() read in full.
Reviewer: fresh independent Opus reviewer, review 3. Probes: C:/t/vis-runs/scratch/oq/review3-OQ-00c/ (scripts and outputs), all through
  bounded_run, 0 survivors each.

In one paragraph: the three cases review 2 named are fixed and the refactor is clean, but the DEFECT CLASS is still open. The second `answers` route
  ("names the sibling's enzyme and one of its molecules") lets a wrong molecule be its own excuse. Review 2's exact scenario (a sibling refuses the
  step, yet its product there is reported nowhere) still happens on the real artemisinin payload. A related leak in finding 5 (a comma inside a
  chemical name) makes a wrong enzyme invisible. Both are small fixes; I tried both together in scratch with no as-run score change.

Findings (most severe first):

  [blocking] src/t2pw/vision/checks/output_checks.py:1495-1498 with 1501-1503: the enzyme route of `answers` counts ANY molecule shared between the
    payload step and the sibling, including the added molecule itself. So a payload step whose enzyme also does another reference step gets every
    molecule of that other step excused as soon as one of them is wrongly added. The sibling need not be a candidate for the payload step, so it
    neither scores nor refuses it: the addition is reported nowhere (not in wrongly_added, participants.wrong or step_fit) and the status does
    not move. Reproduced on the real artemisinin payload of oq00c-d with the merged reference (rv3_probe2.py, rv3-probe2.txt); "integration" is
    the 15316a65 code with the reference's lists flattened:
      - #4 (artemisinic aldehyde -> artemisinic acid; ALDH1, CYP71AV1) + 'dihydroartemisinic aldehyde' as a product. That is T8's product (enzyme
        DBR2), from the same stated substrate: review 2's branch point. T8 refuses #4 ("the payload step names ALDH1 complex / CYP71AV1 complex,
        the reference DBR2"), but T9 (another ALDH1 step) excuses it. Head: wrongly_added [], T7 still not_anchored. Integration: (T7, #4, ...).
      - #4 + 'dihydroartemisinic acid' (the other branch's product): head []; integration (T7, #4).
      - #6 (ALDH1) + 'artemisinic aldehyde' as a product: head []; integration (T9, #6).
      - #4 + 'amorpha-4,11-diene' and #3 + 'artemisinic acid' as products: head []; integration T7 / T5.
    Not the documented residual: these payload steps name enzymes. Real papers give one enzyme several reactions (the quote behind T7 and T9 is
    "ALDH1 can catalyze the oxidation of AO or DHAO to produce AA and DHAA"), so this is a likely extraction or anchoring error.
    Systematic count (rv3_enum.py: every reference molecule added to every reaction, both sides, 3,304 variants): additions silent only because of
    `answers`: artemisinin 50, irinotecan 20, urea 8, biotin 0.
    Bounded fix (scratch variant oc_v3.py): keep the enzyme route apart from `said`, and in lumped_with() let a sibling reached by that route excuse
    molecule m only when the payload step shares another stated or implied molecule with it, not m itself. Result: the five cases above are
    reported; all four as-run scores equal head; review 2's cases and the 'ASS1 and ASL' lump (#9, fumarate) stay right; rows 2a-2d stay gone,
    also on the merge-preview source with the oq-wA2 payload and with the old reftree reference (rv3-merged.txt). Accepted residual to
    document: consecutive steps of one enzyme that share an intermediate (CYP71AV1 T5/T6/T7) and #12, which names both CPS1 and OTC.
    Tests to add: (a) s1 a->b, s2 a->c by E2, s3 c->d by E1; c on the E1 payload step is wrong for s1 and s2 lists it under `rejected`;
    (b) s1 a->b and s2 c->d, both E1; d on the first payload step is wrong for s1. Keep test_r5_one_payload_step... green.

  [blocking] output_checks.py `_split_names` / `_name_variants` (brief finding 5, "a comma fragment is an identity key"): a comma INSIDE a chemical
    name is still split. The merged reference's aka "Amorpha-4,11-diene synthase" (ADS) yields the keys 'amorpha4' and '11dienesynthase'; the
    payload's CYP71AV1 row carries "Amorpha-4,11-diene 12-monooxygenase", which also yields 'amorpha4'. So CYP71AV1 counts as ADS.
    Reproduced on the real artemisinin payload (rv3_comma2.py): put CYP71AV1 on #2 (FPP -> amorphadiene) in place of ADS, so ADS is on no step.
    Head: enzymes found 7, ADS not missing, T4 `equals`, step_fit []. Control with DBR2 on #2: T4 refuses it and step_fit names it, but ADS still
    reads found through CYP71AV1 on the other steps. Integration lists ADS as missing in both cases (it reads no aka), so this is worse than
    integration. The same key makes T4 "answer" #3, #4 and #7, so farnesyl diphosphate added to them is silent at head (integration reports it).
    The existing b5 test covers only the ', mitochondrial' form. Bounded fix: do not split at a comma between two digits
    ((?<!\d),|,(?!\d) in the split pattern). With it (oc_v4.py = v3 + this): CYP71AV1 on #2 is refused and named in step_fit, ADS is missing, and
    FPP on #3 and #7 is reported. Four as-run scores equal head. Add a test with this pair of names.
    Both fixes together: 40/40 00c tests and the 70 fixture-free 00a tests pass when called directly (the fixture-using 00a tests were not run on it).

  [should-fix] output_checks.py, tier 2 loop, and RESULT section 13 "Defect class": a payload step that no reference step accepts OR refuses is named
    nowhere, so any wrong addition on it is silent too. Real cases: urea #4 (ASL), #16 and #21 (iNOS), #24 (eNOS); artemisinin #10 and #11. Putrescine
    on #16 or #4 changes nothing in the score (rv3-probe2.txt); 272 urea and 69 artemisinin additions are silent for this reason. Integration is
    silent on them as well, so this is not a regression and need not block. The RESULT's three-way list of when an addition is reported omits it
    and should say so. Cheap remedy: list such steps (for example `completion.unmatched_payload_steps`) without counting them as wrong, or
    open it as a question with its cost. A1 and A2 read `missing` although #16, #21 and #24 cover them: same cause, worth one line in the RESULT.

  [should-fix] layout_metrics.py:539 and RESULT section 13 ("no number of this branch moves"): the RESULT presents duplicate_names as a kit metric
    only. It is also a term of layout_score (weight 2), which diagram/__init__.py `candidates`/`_draw` uses to pick the DELIVERED drawing, so the line
    can change the served style once stubs exist. I measured it on the OQ-60 tree with its own payloads (rv3-layout60.txt): urea falls 24 -> 20 on
    every candidate alike and the pick is the same on all four pathways. Harmless today; the RESULT must state the coupling, and the first kit
    run after OQ-60 merges should compare the picked style.

  [nit] the f6 ruff step covers output_checks.py and the two test files, not layout_metrics.py. I ran it on that file: clean.

Questions asked, answered:
  (1) Review 2's named cases: closed. putrescine on #2 -> (U3); glutamine and glutamate on #1 -> (U2); spermine on #18 -> (A4); controls unchanged.
      An enzyme-less ODC1 step + citrulline is reported (A3), because the place refuses U3. The class: NOT closed, see the first finding.
      Rows 2a-2d are gone as run. Transports: a second cargo added through `elements_with_states` never reaches the drawing model (only `cargo`
      does), so score() cannot see it; transport additions are therefore not tested beyond reading the code.
  (2) contradiction(): no behaviour change in the candidate loop. Same two tests, same reason text. The whole score() output, new against
      ca5b795c, is identical on all four payloads (json.dumps sort_keys), and equal to the saved totals.
  (3) The one-liner is correct: it strips only a leading number followed by a space, and '2 L-arginine' still counts. Tested; the old line fails
      the test (f6 old-code run). No effect without stubs: auto.svg is byte-identical in oq00c-d and oq00c-e. Being outside the boundary is
      acceptable: separate commit, named in the RESULT, one line. See the should-fix on its coupling.
  (4) Tests: on ca5b795c's output_checks.py 5 of the 8 review-2 tests fail and 3 pass (as-run control, spermine control, residual); all 40 pass on
      head. No existing test line was removed or changed in this round.
  (5) Evidence, read myself. f6 log: HEAD e0b6af91, empty status; new 129 passed; old code 35 failed, 5 passed; vision 456 passed, 1 skipped;
      ruff clean; every "FINAL SURVIVING COUNT" 0; BW_EXIT=0. Kit oq00c-e vs oq00c-d: checks.json, final_payload.json, served.sbml, stages.json and
      drawing.json byte-identical on all four; score.json differs only in reference_source.git_head. Clean tree, merged reference hashes.
      The evidence kit copy equals the live kit except rhea_cache.
  (6) Boundary: only output_checks.py, layout_metrics.py, the 00c test file and docs/evidence changed. No cache, .env or *quarantine_report.json.
      No golden-seam file. No pathway or molecule name in the added source code (comments aside).
  Merge preview against integration f253dace (it moved on from d2d7d4cc, docs only): clean, tree 69ec2f3d. Integration has not touched
      src/t2pw/vision/checks/ or these tests. Head's score() on the merged source with the oq-wA2 payloads: only (U2, #1, AMP).

Not checked: the scratch fixes through pinned_pytest, the vision chunk or the kit (the fix worker must do that); a live run where anchoring
  really picks a wrong record (all cases are synthetic edits of real payloads); the one-liner on the OQ-61 tree; SMOKE and golden-seam.

Rule slips (reviewer): one `perl -pi` edit of my own scratch script, and several bash heredocs that wrote scratch scripts and this file (none fed
  python). Nothing in the worktree was changed except this file.
