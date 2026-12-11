VERDICT: CHANGES
Reviewed: oq/OQ-00a-check-kit 2ab0f09a24086f44aed56ac2b9c0354135afc8bb..139d90f8b1d0e6b3d00afa594d91460f74888c26 (code 99d40a9f; kit C:/t/vis-runs/oqkit/; runs oq-base11, oq-base12; references oq/OQ-00b-reference @ a53b33d9)

Hand-check on real data (oq-base11 final_payload.json, SVG data-comp, served.sbml, the OQ-00b references):
  checks.json findings  checked 31, wrong 0 (biotin: glycogen name 1, duplicate_step 5, place_label 1, two-species 2; irinotecan: duplicate_step 2,
                        r_1 places 4 against the r_1 speciesReferences and data-comp="liver"; urea: place_gap 7 against every reaction's sides and places,
                        duplicate_step 2 errors + 3 cell-type warnings, names 4)
  score.json results    checked 26, wrong 9 (biotin: S1, S2 incomplete right; S6 equals right; BioY missing, regulation 0/2, glycogen must-not right;
                        S7 equals WRONG, places 3/3 WRONG. irinotecan: I1, I2 incomplete, I6 equals, BChE missing, 4 reference_problems right;
                        I7, I8 missing WRONG, regulation 6 wrong + 2 missing WRONG. urea: U2 wrong (AMP), U7 equals, '2 ATP' problem right;
                        participants-wrong, enzymes-wrong, wrongly_added WRONG. artemisinin: T2 incomplete, T10 equals right; T1 wrong WRONG)
  Probes (C:/t/vis-runs/scratch/oq/review3-OQ-00a/probe1.py, probe2.py, *.txt; bounded_run, 0 survivors) reproduce every WRONG below.

Findings (most severe first):
  [blocking] src/t2pw/vision/checks/output_checks.py:1204-1205 (score, tier 2 candidate steps): a payload step is a candidate for a reference
    step when its participants on EITHER side share one molecule with `in` and one with `out` (`(p["left"] | p["right"]) & ix["in"]`). Direction
    is never read, and for a transport neither are the places. Then "incomplete"/"not_anchored"/"wrong" are given without a direction test, and
    every candidate's extras go into wrongly_added. Failure scenarios, real data:
    (a) biotin S7 (release, "cell -> environment"; RHEA:28458) is "equals", matched by the four IMPORT transports (probe1: all four move
        extracellular/cell -> cytoplasm). The payload has no release step. A step the pipeline never made counts as ok in PLAN 8.1.
    (b) artemisinin T1 (IPP -> DMAPP, IDI1, RHEA:23284) has no payload step, but '#9 FPP synthase' (IPP + DMAPP -> FPP) is a candidate:
        T1 reads "wrong" with "farnesyl diphosphate" wrongly added, instead of "missing" (rank puts "wrong" above "missing").
    (c) urea U5 and U6 (citrulline -> arginine) take '#21 iNOS' and '#24 eNOS' (arginine -> citrulline + NO) as candidates: 8 of the 10
        wrongly_added items (NO x4, NADPH x2, tetrahydrobiopterin x2) are those steps' own products and cofactors, not additions to U5/U6.
    (d) irinotecan I2 (SN-38 -> SN-38G) takes '#4 SN-38G deconjugation' as a candidate, I9 takes '#1 glucuronidation': a payload holding only
        the reverse of a stated step scores "incomplete", never "missing".
    Fix: a reaction candidate needs stated `in` on the payload's left and `out` on its right (either orientation only when the reference
    `reversible` is true or the payload direction is reversible); a transport candidate needs the stated from -> to places (parse the "a -> b"
    of `stated.place`, with `_place_eq`) when the reference states them. Failing tests: a reversed reaction and an export-vs-import transport
    are "missing"; the real-data cases above then read biotin S7 missing, artemisinin T1 missing, urea wrongly_added 2 (AMP, fumarate).
  [blocking] output_checks.py:983-989, 1160-1165 (score, places): `_place_eq` is a token-subset test in either direction, and reference places
    are free text holding several places ("environment -> cell", "cytoplasm (biosynthesis); cell membrane and environment (transport)").
    The default place 'cell' is a subset of all of them. Failure scenario (probe2 (a)): biotin with every state set to subcellular 'cell'
    (what a pipeline that places nothing gives; the payload's own __auto_state__ is 'cell') scores places 3 of 3, recall 100%, wrong 0.
    A pipeline doing nothing passes the places tier. Fix: split each reference place on ';', ',', ' and ', '->' and parentheses into single
    places; a payload place matches a single reference place when the reference's tokens are a subset of the payload's (not the reverse);
    'cell' / 'whole cell' / unknown never match. Failing test: all-'cell' biotin-shaped payload has places recall < 100%.
  [blocking] output_checks.py:1075, 1089-1093, 1166-1183 (score reads only part of the reference, and says nothing): (1) urea_cycle.json has
    a top-level `secondary_steps` list (A1-A8: NOS x2, ODC1, spermidine synthase, spermine synthase, ARG2, glutamine synthetase, sGC), all
    quoted, paper-stated steps. The score never reads it. Its molecules and enzymes are then scored "wrong": probe2 (b) shows 12 of the 19
    urea stated_wrong items are paper-stated content (participants wrong 10 -> 2, enzymes wrong 7 -> 3 once secondary_steps are scored).
    (2) `stated.cofactors` (tetrahydrobiopterin, A1/A2) is unread. (3) `regulation[].target_step` is unread, and the loop `break`s after the
    first matching payload link: irinotecan's 6 regulation "wrong" (ketoconazole, ritonavir, sorafenib -> CYP3A4 and CYP3A5) are all stated
    by the paper (probe1 lists the 8 drawn links; reference I3 enzymes are CYP3A4, CYP3A5), and ketoconazole/ritonavir -> CYP3A read "missing".
    (4) `_name_variants` keeps a parenthesised list as one key, so "NOS (nNOS, iNOS, eNOS)" never answers to 'iNOS'. None of this reaches
    `reference_problems` or the summary, so "wrong 19 / added-wrong 10" reads as a payload verdict. REVIEW item 8 (nothing lost silently).
    Fix: score `secondary_steps` as steps (keep their `tier`); read `stated.cofactors` as stated participants; resolve a regulation target
    through `target_step`'s stated enzymes as well as its text; count every payload link that matches a reference link as found (no `break`);
    split parenthesised lists on commas in `_name_variants`; and add to `reference_problems` every top-level key and every `stated` key the
    score does not read, so the summary count shows it. Tests for each. The orchestrator may also send sorafenib's two-target entry and
    `secondary_steps` (not in the OQ-00b format) back to OQ-00b; the kit must still name them.
  [should-fix] output_checks.py:1087-1100, 1220: a reference step whose stated in or out resolves to nothing (a reference problem) has no
    candidates and is scored "missing". Failure scenario: irinotecan I7, I8 ("SN-38 in liver" -> "SN-38 in gut lumen") read "missing" though
    the payload has T#1/T#4 and T#2/T#5 (probe1). Review 2 asked that such names be named, not scored. Fix: status "reference_problem",
    excluded from completion counts.
  [should-fix] oqkit/oq_inner.sh:9, oq_run.py:133: score.json depends on OQ_REF_TREE, which HEAD.txt, run.json and score.json do not record
    (oq-base11/HEAD.txt names only the tree). After OQ-00b is amended (it will be, see above), two runs scored against different reference
    versions compare as if alike. Fix: write the reference folder and its git SHA (or each file's sha256) into HEAD.txt and score.json.
  [should-fix] docs/output_quality/results/OQ-00a.md:169-170: two diagnoses are false. Artemisinin T1 is IPP -> DMAPP by IDI1 (reference
    line 41), not "IPP+DMAPP to GPP"; it reads "wrong" because of the direction-blind matching, not granularity. "The reference is narrower
    than the payload" for urea is false: those steps are in the reference's `secondary_steps`, which the score does not read.
  [nit] output_checks.py:973: PLAN 8.6 (an unbalanced anchored step is an error) has no TODO(OQ-40) label in the module; only 8.5 does (line 815).
  [nit] tests/test_oq_00a_output_checks.py (test_model_vs_drawing_a_link_to_another_target...): the assertion is inside
    `if not any(regulators)`; once OQ-13's renderer draws regulators the test asserts nothing. Assert the guard's branch explicitly.
  [nit] oqkit/README.md:63 lists the completion statuses without "incomplete".

Decided earlier, confirmed: PLAN 8.5 anchor rule and 8.6 wait for OQ-40 (TODO for 8.5 at output_checks.py:815); 8.8 second reader accepted.

Checked and found sound:
  Boundary: new files only (output_checks.py, tests/test_oq_00a_output_checks.py, docs under docs/output_quality/). No existing source, no golden-seam file, no cache, no *quarantine_report.json, no new dependency, no network or LLM.
  Kit copy: all 10 files in evidence/OQ-00a/oqkit/ are byte-identical (cmp) to C:/t/vis-runs/oqkit/.
  oq-base11 and oq-base12: HEAD.txt sha 99d40a9f, tree clean but for the untracked review-2.md; checks.json, score.json, served.sbml, drawing.json sha256-identical for all four.
  Review 2 blocking: stated names resolve through `_Mols.resolve` (artemisinin participants 10/10, biotin and urea steps no longer missing); unresolvable names go to reference_problems and are never minted; complex components feed `aliases()` (irinotecan enzymes 7/8, urea 6/6). Tests fail on the old code (old `mols.add` mints "alpha (AL)"; old `aliases` lacks components; `reference_problems` key absent).
  Review 2 should-fix: modifier links must end at the step's enzyme; regulation keyed on (source, target, effect) with the relationship text; cell-type refinement duplicates (urea third copy: 3 duplicate_step_main warnings, right: #11/#12 differ by Pi); mitochondria fold (urea places 6/6). Each has a failing-case test; each fails on 2db086d4 by reading.
  Review 2 nits: no run.json means FAILED/NOT COMPARED; oq_one.sh writes its own HEAD.txt; pyrophosphate/diphosphate fold.
  Known defects of both lists on this code (oq-base11): biotin glycogen (names, and must_not_appear), duplicate steps, dethibiotin/dethiobiotin "2 SBML species", 4 transports without transporter (and BioY missing in the score); irinotecan liver reactions drawn 'liver', SBML 'unspecified location'/'blood'; one molecule several SBML species; urea duplicates and the third copy, ornithine cytosol -> matrix place_gap; 0 stated stoichiometry on all four; no cofactors against the reference (biotin 5, irinotecan 6, artemisinin 7 steps "incomplete").
  A pipeline doing nothing fails the checks (9-57 errors per pathway) and the completion tier ("incomplete" where the reference has a record), except as in blocking 1(a) and 2.

Test runner (independent): C:/t/vis-runs/logs/oq/OQ-00a-r2.log on HEAD 139d90f8: 76 passed in 2.75 s, EXIT_pytest=0, BW_EXIT=0, 0 surviving,
  heavy lock acquired and released. The tree was clean apart from this untracked review-3.md. The tests pass, but none of them covers blocking 1-3:
  no test checks direction, default places or unread reference sections.

Not checked:
  The PNGs by eye; the kit with apply_output_stages present (OQ-02 not in this tree); the 36 irinotecan and 57 artemisinin drawing_vs_sbml errors beyond a sample of 4; model_vs_drawing findings against the SVGs (review 2 did).
  Whether urea 'fumarate' on the lumped '#9 ASS1 and ASL' counts as wrongly added to U5 (the reference marks U5/U6 `lumped_group`, which the score also does not read).
  Rule slip by me: one read-only `python -I -c "print(1)"` while checking a file (RULES section 3 forbids `python -c`); no effect. All probes ran as script files through bounded_run.
