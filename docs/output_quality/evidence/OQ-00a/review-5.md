VERDICT: APPROVE
Reviewed: oq/OQ-00a-check-kit 2ab0f09a24086f44aed56ac2b9c0354135afc8bb..784b6d99 (merge-base with oq/integration = 2ab0f09a; code last changed in 5d3f1801,
  5d3f1801..784b6d99 touches no src or test file; round-4 delta 5acd18e1..784b6d99 read in full). Kit C:/t/vis-runs/oqkit/; runs oq-base15, oq-base16
  (both on 5d3f1801, references = OQ-00b a53b33d9 via OQ_REF_TREE, sha256 lines in HEAD.txt). Judged under ruling (c): checks fully; score for label
  honesty and reference-independent bugs; OQ-00c list for completeness and honesty.

Findings (most severe first):
  No blocking finding.
  [nit] docs/output_quality/results/OQ-00a.md:279 (OQ-00c list item 7): lists review 4's test nit as not fixed, but 5d3f1801 fixed it
    (tests/test_oq_00a_output_checks.py:784-786 now gives the reference step the place 'cell'). The list under-claims; drop item 7 or mark it fixed.
  [nit] docs/output_quality/results/OQ-00a.md:210 ends "4 of 4 right" although the same line now marks the A2 reading FALSE: it is 3 of 4.
  [nit] output_checks.py:1263-1266, 1306: `group_mols` takes every member's stated AND record molecules, currency included. A payload step matched to
    one member that adds a molecule found only in another member's record (e.g. H2O or ATP of the other half) is not counted as wrongly added.
    Scenario: lumped group A->B (record A+ATP->B+ADP), B->C (record B+H2O->C); payload A->B with H2O added: no wrongly_added. This is the shape review 4
    prescribed and changes nothing on the four pathways (wrongly_added only fell, by fumarate); hand it to OQ-00c with the other score items.
  [nit] PLAN 8.8, second reader (output_checks.py:697-727): `_sbml_structure` is an ElementTree read of ids, compartment and species references, not a
    second SBML library. Decided: NOT blocking. The OQ-00a brief (item 4) asks only for libsbml 0 errors and 0 species/reactions without a glyph,
    both done; libsbml is the only SBML library in the venv and RULES forbid a new dependency. Name it for OQ-70 (SBML completeness) if the PO wants
    a real second loader.

Review 4 items, each checked on the actual diff and real data:
  blocking (lumped steps, record sides): FIXED. 1266 builds the group set, 1306 removes it from extras, 1300 makes a step a candidate on the record's
    non-currency sides. Tests: test_score_a_lumped_payload_step_is_not_accused... fails without the fix by reading (gamma would be an extra; the test's
    own second half asserts exactly that); test_score_a_step_equal_to_the_records_own_sides... fails without it (stated in 'alpha' matches no step:
    'missing', not 'equals' via #1). Real data oq-base15: artemisinin wrongly_added 0 and T3 'partial' via #9 (was 'wrong'); urea U5 'partial'
    (#13), U6 'equals' via #14 ASL reaction, wrongly_added 3 (AMP, L-arginine, tetrahydrobiopterin; fumarate gone). compare-oq-base13-vs-oq-base15.md
    shows only score.json moved; checks.json byte-identical to oq-base13 on all four (cmp).
  should-fix 1-6 and nit 8: listed under "Owned by OQ-00c" (RESULT 269-280), each with file:line, failure scenario and format-caused or
    format-independent; review 4's reference-defect paragraph is carried over (286-296), as are the known wrong identifiers. PLAN 8.5 (item 9),
    PLAN 8.6 (item 10) and the T2PW_RHEA_ANCHORING note (284) are present. Complete and honest, except the item-7 nit above.
  should-fix RESULT false claims: corrected in place at 170, 193, 208, 210, 220 and summarised at 298-303 (see the line-210 nit).

Known defects (brief "Done when" and ORCHESTRATOR "The kit must catch what we already know"), each found in oq-base15 checks.json on unchanged
pipeline code and hand-checked against final_payload.json, served.sbml and the SVGs:
  biotin: names error "displayed name 'glycogen' ... not the paper's name 'biotin'"; invariants:duplicate_step 5 errors (BioF #1/#5, BioA #2/#6,
    BioD #3/#7, two transport pairs); drawing_vs_sbml "one drawn molecule in one place is 2 SBML species: 'dethibiotin' ... 'dethiobiotin'";
    transport_without_transporter 4 warnings (payload transports 'BioY-mediated biotin import' etc. have "transporters": []; stage1 names BioY 28 times).
  irinotecan: 36 drawing_vs_sbml errors; liver reactions drawn in 'liver' ("all in liver unless labelled" in auto.svg), SBML r_1 uses
    s_*_unspecified_location species; SN-38, SN-38G, irinotecan drawn in 3 places are 4, 4 and 5 SBML species (s_2_bile/blood/gut_lumen/liver/
    unspecified_location seen in served.sbml).
  urea cycle: duplicate_step OTC #2/#8 and ARG1 #5/#10 (errors), CPS1/OTC/ARG1 triplicates as duplicate_step_main warnings; place_gap
    "molecule ornithine: used in 'mitochondrial matrix (hepatocyte)' but made only in 'cytosol (hepatocyte)' and 'cytosol'" (the payload's only
    transports move citrulline).
  all four: stoichiometry_not_stated 0 of 27 / 28 / 87 / 25; no cofactors against the reference: 'incomplete' steps 5 / 6 / 4 / 7.
  Spot check beyond earlier samples: artemisinin 57 drawing_vs_sbml errors are real (drawing one band 'glandular trichomes'; SBML r_10 species
    s_9_cell, s_10_cell, s_11_cell, enzyme in unspecified_location).

Checked and found sound:
  Boundary: every path in 2ab0f09a..784b6d99 is an Add; outside docs/output_quality/ only output_checks.py and tests/test_oq_00a_output_checks.py.
    No golden-seam file, cache, .env or *quarantine_report.json.
  Kit copy: all 10 files of C:/t/vis-runs/oqkit/ are cmp-identical to evidence/OQ-00a/oqkit/, and the live folder holds no other file.
  Evidence oq-base15: checks.json, score.json, drawing.json, summary.md and HEAD.txt cmp-identical to C:/t/vis-runs/out/oq/oq-base15/.
  Determinism: oq-base15 vs oq-base16 cmp-identical for checks.json, score.json, served.sbml, auto.svg on all four.
  Provisional label: score.json top-level "provisional" on all four; summary.md "Column 1 is PROVISIONAL: scored against an unreviewed reference
    (OQ-00b)."; kit README line 62. SCORE_PROVISIONAL constant (1114) is the one source. "Reference used" (RESULT 261-263) is accurate: the score is
    against a53b33d9, the label names no SHA, and OQ-00c re-scores against the merged reference.
  Score numbers in RESULT 241-248 equal oq-base15 score.json totals (recall 78.9/80.0/53.4/76.0, wrong 1/2/4/1, wrongly_added 0/0/3/0).
  Focused run OQ-00a-r4 (after 784b6d99 was committed): 89 passed, EXIT 0, BW_EXIT=0, FINAL SURVIVING COUNT 0, heavy lock acquired and released.
    pytest-focused-r4.txt and .pin.json are cmp-identical to C:/t/vis-runs/logs/oq/OQ-00a-r4.log and OQ-00a-r4.pin.json; pin: no violations,
    expected tree C:/t/oq/OQ-00a.

Not checked:
  The PNGs by eye; the kit with apply_output_stages or T2PW_RHEA_ANCHORING=1 (not in this tree); the kit against the merged OQ-00b reference
  (OQ-00c's job). I ran no tests and no kit label of my own: the code is unchanged since the r4 run, and the two new score tests were judged by
  reading against the fixtures (base(), REF, completed_ref()). Review 1-3 items on the checks: relied on their confirmations plus the byte-identical
  checks.json since oq-base11, and re-verified only the known-defect items above.
  Rule slips: none. Read-only commands only; no python run; writes: this file and the commit asked for.
