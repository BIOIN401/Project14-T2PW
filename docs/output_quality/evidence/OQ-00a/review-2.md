VERDICT: CHANGES
Reviewed: oq/OQ-00a-check-kit 2ab0f09a24086f44aed56ac2b9c0354135afc8bb..2db086d487b2edbee8a7948a12a6ed9e0c9b5eb3 (code 12155915 + one comment line; kit C:/t/vis-runs/oqkit/; runs oq-base5, oq-base6, and my own rv2-OQ-00a-stale)

Hand-check against final_payload.json, the SVGs (data-comp, data-ent) and served.sbml (oq-base5):
  reported errors   checked 35, wrong 0 (biotin names 1, duplicate_step 5, two-species 2, place_label 2; urea place_gap 7 against the
                    reaction list, duplicate_step 3, names 4, model_vs_drawing 2 (SIRT5, galectin-12), CPS1 no species 1; irinotecan duplicate_step 2,
                    R1/R3 places 6 against r_1/r_3 species compartments and the SVG data-comp)
  "clean" results   checked 4, wrong 1: biotin's 4 transports agree drawing vs SBML (glycogen in c_cell/c_cytoplasm, data-comp cell/cytoplasm), irinotecan R5 (GUS, gut lumen)
                    agrees, biotin model_vs_drawing 0 errors holds (the misspelled KAPA resolves to the drawn row); urea "no duplicate" for the third copy of
                    the cycle (#11-#15) is wrong (should-fix 3)
  score on the real OQ-00b references (branch oq/OQ-00b-reference a53b33d9, committed after this fix round): wrong on all four (blocking 1)

Findings (most severe first):
  [blocking] src/t2pw/vision/checks/output_checks.py:1043-1047 with 1000-1009 (score, stated names) and 1060-1061, 1083-1090 (enzymes): run on the
    real reference files, PLAN 8.1 is unusable. The stated names in OQ-00b are the paper's phrasing, e.g. artemisinin "isopentenyl pyrophosphate (IPP)",
    biotin "7-keto-8-aminopelarogonic acid (KAPA)", urea "N-acetylglutamate (NAG)", while `molecules[].aka` holds "IPP" and "isopentenyl
    pyrophosphate". `mols.add(n)` matches the whole folded string only, finds nothing, and silently mints a new reference molecule. The drawn molecule then
    matches the real `molecules` entry by ChEBI, a different index. Failure scenario, real data (scratch score_probe.py, oq-base5 payloads, OQ-00b refs):
    artemisinin participants found 0 of 11, all 11 steps "missing", 'artemisinin' and DMAPP "wrong", though the payload has every step; biotin 6 of 7 steps
    "missing" (S2-S5 are drawn); urea U1, U5, U6 "missing". So the known defect "no cofactors against the reference" is reported as "step missing", a
    different and false defect, and no later task can reach 100% recall or "equals" on those steps. Enzymes: a drawn enzyme is a complex row named by its
    UniProt name ('Cocaine esterase', component CES2); `aliases()` holds the complex row's own names only. Irinotecan enzymes found 0 of 8 with 7 "wrong";
    urea 1 of 6 with 12 "wrong". Probes P3 and P4 reproduce both on the test's tiny payload: stated "alpha (AL)" gives found 0 of 3, 3 steps missing;
    a complex "Enzyme one complex long name" over 'Enz one' gives Enz one missing and the complex wrong.
    Fix: (a) resolve each stated name (in, out, cargo, molecules) through `_name_variants` against the `molecules` name and aka lists before adding it.
    (b) A stated name that still matches no `molecules` entry goes into a new `score["reference_problems"]` list and the summary shows a count.
    It is never added as a new molecule. Some OQ-00b strings ("2 ATP", "SN-38 in gut lumen", "citrulline (cytosol)") are notes written into names.
    The orchestrator should send those back to OQ-00b; the kit must name them, not score them.
    (c) For enzymes and transporters, include the names of each complex's component rows (name, raw_name, gene names, `_carried_names`) in `aliases()`.
    Add tests: a stated "X (ABBR)" resolves; an unresolvable stated name is reported, not minted; a complex-wrapped enzyme is found.
    Then re-run the score on the four OQ-00b references and hand-check one step per pathway.
  [should-fix] output_checks.py:292 (_step_participants): a modifier counts as drawn when its entity is in ANY drawn interaction, whatever the target.
    Failure scenario (probe P1): activator 'Regulator one' of reaction 0, also the source of an unrelated interaction 'Regulator one -> Enz two'.
    The base drawing drops the step's regulation and the check reports nothing. Fix: accept an interaction only when it ends at this step's
    enzyme(s) or this step.
  [should-fix] output_checks.py:604-605 (drawing_vs_sbml regulation): only (source, target) pairs are compared. The docstring says kind is compared,
    and PLAN 8.3 says "same regulators", but kind is not. Failure scenario (probe P2): the drawing has Enz one activating Enz two, the SBML
    t2pw:interaction says kind inhibition, sign negative, and the check returns 0 findings. Fix: key on (source, target, effect) using `_effect` on
    both sides. Add a failing test.
  [should-fix] output_checks.py:808-820 (duplicate_step): the place key is the exact (location, cell type). A copy whose state lacks the cell type
    is a different place. Failure scenario, real data: urea's third copy of the cycle (#11 CPS1, #12 OTC, #13 ASS1, #14 ASL, #15 ARG1) sits in
    'mitochondrial matrix' / 'cytosol'. The first two copies are in '... (hepatocyte)'. It has no duplicate finding (probe P6 reproduces).
    The ORCHESTRATOR item "the cycle present more than once" is reported only for copies 1 and 2. Fix: a warning (or error) for equal sides in
    places with the same subcellular location where one place's cell type is missing.
  [should-fix] output_checks.py:960-966 (_place_eq): 'mitochondria' vs 'mitochondrial matrix (hepatocyte)' do not match. Urea gives places missing
    ['mitochondria'] (probe P5 reproduces). Add stem or synonym folding (mitochondria/mitochondrial, cytosol/cytoplasm already there) with the blocking fix.
  [nit] oqkit/oq_summary.py:51 and oq_compare.py:41: when oq_run.py dies before it writes run.json (for example a runs-file line without a TAB:
    `line.split("\t")[:2]` raises), the summary falls back to listing folders. It shows the previous run's checks.json under the new HEAD.txt.
    Fix: no run.json means FAILED for every folder.
  [nit] oqkit/oq_one.sh: it leaves an earlier oq.sh HEAD.txt in place under the label. That HEAD.txt then describes a different tree.
  [nit] PLAN 8.6: unbalanced_step is `info` for every step. Once OQ-40 defines "anchored", an unbalanced anchored step must be an error. Put this
    in OQ-40's brief together with the 8.5 anchor TODO.

Decisions asked of me:
  PLAN 8.5 "share an anchor" (TODO at output_checks.py:805): not blocking. The anchor field does not exist until OQ-40. The orchestrator must
    add "extend duplicate_step with the anchor key, with a failing test" to OQ-40's done-when, or it will be forgotten.
  PLAN 8.8 second reader (_sbml_structure, ElementTree): not blocking. It loads the file independently of libsbml and checks ids and
    references, and it has a failing test. A second SBML library would be a new dependency. libsbml ran in every kit run (0 errors).
  Review 1 blocking 3 (stale files): verified by run. Label rv2-OQ-00a-stale, run A (biotin, real run) then run B (biotin pointing to a missing dir), both
    through oq.sh and the queue on head 2db086d4. After B: biotin/ holds only error.txt and an empty png/, summary.md has a FAILED row with no
    numbers and the "FAILED pathways" line, HEAD.txt carries 2db086d4 and runs-B.tsv, and oq_compare reports NOT COMPARED, never "byte-identical".

Checked and found sound:
  Boundary: new files only (output_checks.py, tests/test_oq_00a_output_checks.py, docs under docs/output_quality/). No existing source, no golden-seam file, no cache, no quarantine_report.json, no new dependency.
  Committed oqkit copy is byte-identical (cmp) to C:/t/vis-runs/oqkit/ for all 10 files. Committed oq-base5 checks.json equals the live run.
  Code of the runs: 12155915..2db086d4 differs in one comment line; my run A on 2db086d4 gives biotin checks.json byte-identical to oq-base5. oq-base5 and oq-base6 identical for all four (checks.json and served.sbml).
  Review 1 blocking 1: _step_participants resolves every input, output, enzyme, every modifier, cargo and transporter. Real data: urea SIRT5 complex (#11) and galectin-12 complex (#15) are errors. The activator test fails on the old code (it asserts that exact error).
  Review 1 blocking 2a/2b: 'incomplete' status and no `if ref_n else []`. Tests fail on the old code. Real data: irinotecan steps with a usable Rhea record are 'incomplete', not ok.
  Review 1 should-fix items: resolved_name in carried names; place_gap via _carried; place_label pool; the 2-species test now goes through the multi-species branch; HEAD.txt is written by oq_inner.sh; ADP/ATP no longer near-duplicates. Each has a failing-case test.
  ORCHESTRATOR / brief known defects on unchanged code (oq-base5), each found in checks.json: biotin glycogen (names row 5); biotin duplicate steps (3 reaction pairs, 2 transport pairs); dethibiotin beside dethiobiotin ("is 2 SBML species"); 4 transports without transporter (warning; Stage 1 is not read, which the RESULT doc says); irinotecan liver reactions drawn 'liver', SBML 'unspecified location'/'blood'/'cell'; irinotecan, SN-38 and SN-38G each 3 drawn places, 4-5 SBML species; urea duplicates (OTC, ARG1, citrulline transport; NAGS and CPS1 as warnings); ornithine made in the cytosol and used in the matrix with no transport; 0 stated stoichiometry on all four (the exporter writes stoichiometry only when stated, sbml.py:674-680). "No cofactors against the reference": no reference in this tree; against OQ-00b it is misreported (blocking 1).
  A pipeline that does nothing cannot pass: unchanged code gives 9-57 errors per pathway, and an unlabelled step that adds nothing is 'incomplete' against a reference completion.
  Test runner: C:/t/vis-runs/logs/oq/OQ-00a-r1.log, 65 passed in 1.75 s, BW_EXIT=0, 0 surviving, heavy lock acquired and released, expected tree C:/t/oq/OQ-00a. 65 def test_ in the file.
  RESULT doc: true to the diff. It flags its stale lines at the top. It states that score was not run on a real reference: OQ-00b committed 12:34, after the 12:25 fix commit.

Not checked:
  The kit with apply_output_stages present (OQ-02 not in this tree). The PNGs by eye. A score hand-check beyond the counts above (blocked by finding 1).
  The irinotecan 'APC' and artemisinin 'dihydroartemisinic acid' rows carry wrong ChEBI ids (Aminopropylcadaverine, Dehydroascorbic acid). No check in
    the brief covers identifier correctness, so the kit is silent. It is reported here for the orchestrator, not as a kit defect.
  My writes outside scratch: C:/t/vis-runs/out/oq/rv2-OQ-00a-stale/ (kit label) and C:/t/vis-runs/out/oq-compare/oq-base5__rv2-OQ-00a-stale/ (oq_compare output). Both are disposable.
  Probe scripts and outputs: C:/t/vis-runs/scratch/oq/review2-OQ-00a/ (dump_findings.py, inspect.py, score_probe.py, probe2.py, *.txt). All ran through bounded_run with 0 survivors.
  The kit runs went through oq.sh and the queue, one at a time. No LLM call and no network.
