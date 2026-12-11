VERDICT: CHANGES
Reviewed: oq/OQ-00a-check-kit 2ab0f09a..49deec4d (code 1ae564eb; kit C:/t/vis-runs/oqkit/, runs oq-base and oq-base2)

Hand-check of base-run errors against final_payload.json, the .svg files and served.sbml of oq-base:
  drawing_vs_sbml  checked 12 (artemisinin 3, irinotecan 4, urea_cycle 3 of 3, biotin 2 of 2), wrong 0
  duplicate_step   checked 10 of 10, wrong 0
  place_gap        checked  9 of 9,  wrong 2 (both irinotecan)
  names            checked  8 of 8,  wrong 3 (urea ATP, ADP, Water)
  place_label      checked  4 of 4,  wrong 2 (urea 'liver', artemisinin 'glandular trichomes')
  Artemisinin's 57 are real. They are not an artefact of how the check reads the files. In the served auto.svg there is one band,
  'glandular trichomes', and all 27 nodes carry data-comp="glandular trichomes". served.sbml puts the same molecules in c_cell
  (the steps on __auto_state__, subcellular 'cell'), in c_cell_line (R1's state and the element_locations of
  artemisinic acid and dihydroartemisinic acid), and every enzyme in c_unspecified_location. This is PLAN F10: the drawing
  falls back to the first state, and the SBML uses element_locations and "unspecified". One cause is counted 57 times:
  39 step-participant findings plus 18 molecule findings.

Findings (most severe first):
  [blocking] src/t2pw/vision/checks/output_checks.py:258-261, 285-288: model_vs_drawing never compares the payload's own
    step participants with the drawing model. It trusts the renderer's report (rep), and that report is blind here:
    drawing_model.py:319-320 filters `modifiers` to role catalyst/enzyme BEFORE the modifiers_not_drawn counter, so an
    activator or inhibitor modifier is dropped and counted nowhere. Failure scenario, real data: in urea_cycle, payload
    reaction 11 'CPS1 reaction' has modifier SIRT5 complex (role activator), and reaction 15 'ARG1 reaction' has
    galectin-12 complex (role inhibitor). Neither appears in any SVG (grep: 0 hits for SIRT5). model_vs_drawing reports
    0 errors. Each gets only a warning, "is in the model but no step uses it", which is false because a step uses it.
    The summary column "2 payload vs drawing" shows 0 for urea_cycle. Reproduced on a tiny payload
    (scratch probe_checks.py): an activator modifier naming a protein that is also an enzyme elsewhere gives
    rep.modifiers_not_drawn=0 and NO model_vs_drawing finding at all. Only drawing_vs_sbml catches it, and only
    because the SBML exporter happens to export the modifier. Fix: for every payload reaction, resolve every name in
    inputs, outputs, enzymes and ALL modifiers (and, for a transport, the cargo or elements and the transporters)
    through the same alias names (_alias_names over dm pointers). Report an error for any name that is not on the
    matching dm step (left, right, enzymes, transporters) and not in a dm interaction. Add a failing test with an
    activator modifier.
  [blocking] output_checks.py:962-965 and 922, 929, 947 (score): item 1 can pass when it must fail.
    (a) A payload step that adds nothing gets status "not_anchored" (`pm <= stated`) and is counted in completion_ok,
    even when the reference has a verified Rhea completion for it and the payload carries no "not anchored" label.
    PLAN 8.1 requires equal to the reference equation OR labelled "not anchored". Reproduced: reference s1 with
    complete RHEA:12345 (alpha + water -> beta), payload alpha -> beta with no label: s1 is 'not_anchored' and
    completion_ok is 3 of 3. A pipeline that never completes anything scores 100%. Fix: return not_anchored only when
    the payload step carries the not-anchored label (or when the reference has no usable complete record). Otherwise
    return "incomplete", and do not count it as ok.
    (b) `"wrong": ... if ref_n else []` (also places and regulation) forces "wrong" to be empty whenever the reference
    lists none. Failure scenario: an artemisinin reference with "regulation": [] and a payload that invents
    "gamma inhibits Enz one" gives regulation wrong = [] and stated_wrong 0 (reproduced). Fix: drop the `if ... else []`.
  [blocking] oqkit/oq_run.py:72 and oq_summary.py:38-41 (also oq_compare.py:47-51): a re-run into an existing label
    deletes only error.txt. A pathway that now raises keeps last run's checks.json, score.json, drawing.json, SVGs and
    SBML. The summary reads checks.json before it looks for error.txt, so it prints the old numbers under the new
    HEAD.txt with no FAILED marker. oq_compare can report that pathway "byte-identical". Failure scenario: run
    `oq.sh C:/t/oq/OQ-13 oq-OQ-13`; review asks for changes; run it again with the same label after a change that
    makes urea_cycle raise. summary.md shows the first run's urea row. Fix: at the start of one(), remove checks.json,
    score.json, drawing.json, stages.json, the SVGs, served.sbml and final_payload.json. In oq_summary and
    oq_compare, give error.txt precedence over checks.json.
  [should-fix] output_checks.py:101-109 (names): _carried_names ignores the mapped record's own name
    (mapping_meta.resolved_name and the chosen candidate's name). Failure scenario, urea_cycle rows 2, 12 and 26: the
    displayed 'Adenosine triphosphate', 'Adenosine diphosphate' and 'Water' each equal mapping_meta.resolved_name, and
    the paper's name (ATP, ADP, H2O) is in the record's synonyms. The kit says "not a name or synonym of its mapped
    record", which is false: 3 false errors. Adding resolved_name still fails biotin 'glycogen'
    (resolved_name 'Biotin', db_row 'glycogen'), so the required catch is kept. The other 4 urea renames rest only on
    db_row.name (Hydrogen carbonate, Fumaric acid, N-Acetyl-L-glutamic acid, Argininosuccinic acid). They are
    reported correctly under the stated rule. Their detail text should say "database name, not the paper's", so that
    OQ-11's reviewer does not read them as identity errors like glycogen.
  [should-fix] output_checks.py:709-719 (place_gap): every transport destination counts as a place where the
    molecule is "made". A molecule that no reaction makes, used in place A and exported from A, is therefore flagged
    in A. Failure scenario, real data: irinotecan is used by the liver reactions and exported liver->bile (T#0) and
    liver->gut lumen (T#3). The kit reports "used in 'liver' but made only in 'bile' and 'gut lumen', and no transport
    brings it", plus the same for the SBML ('blood'). Both are false. Reproduced on a tiny payload. Fix: count a
    transport destination as a source only when the molecule is available at the transport's origin (made there by a
    reaction, or itself brought there). Or report a gap only for molecules a reaction makes somewhere.
  [should-fix] output_checks.py:604-616 (place_label): an audit-added state counts as "stated" only if its own
    evidence quote contains the place. Failure scenario: urea state 'liver tissue' (place 'liver') is flagged
    "not stated in the data", but the paper says "liver" 130 times. Artemisinin's 'glandular trichomes' is likewise
    stated by the paper (4 times) and by another state's evidence. 2 of 4 errors are false, and after OQ-12 these labels
    will still block item 7. Fix: also accept the place when any state's evidence or element_locations evidence, or
    the paper text (oq_run already has its path), contains it. Keep 'cell' and other defaults as they are.
  [should-fix] tests/test_oq_00a_output_checks.py:122-126: the "molecule is two species" test passes through the
    wrong branch. The clone is named 'alfa', which maps to no drawn entity. The assert accepts any detail containing
    "SBML species", so it is satisfied by "SBML species 'alfa' ... is no entity of the drawing". The multi-species
    branch that caught biotin's dethibiotin (output_checks.py:514-516) has no test. Use a clone whose name is a synonym
    of the drawn row and assert "is 2 SBML species". These checks have no failing-case test either:
    drawing_vs_sbml regulation-link mismatch, role mismatch or absence ("catalyst in the drawing, absent in the
    SBML"), a reaction missing on either side; model_vs_drawing node with no entity, junction with no process,
    process-count mismatch; invariants duplicate transports, SBML-level place_gap and transport_same_place,
    repeated_row, unbalanced_step. The withheld-transport test mocks rep and does not drive the drawing model.
  [should-fix] oqkit/oq.sh:16: HEAD.txt records the tree's SHA and status when the job is queued, not when it runs.
    The queue can wait hours, so a commit made meanwhile is drawn under the old SHA. Write HEAD.txt from oq_inner.sh.
  [should-fix] docs/output_quality/results/OQ-00a.md:10, 17: "one passing and one failing payload per check" and
    "no payload-vs-drawing error" are not true (see above). The 33 warnings hide 2 real undrawn modifiers
    (SIRT5 complex, galectin-12 complex). The other 31 are protein rows behind "X complex" wrappers and the 'Unknown'
    placeholder (F8). A warning is the right level for those 31; it is the wrong level for the 2.
  [nit] output_checks.py:664-675: duplicate_step_main (cofactors ignored) is only a warning, so urea's CPS1 #1/#7 and
    NAGS #0/#6 (F2 copies differing only in by-products) are not counted in summary column 5. The "share an anchor"
    clause of PLAN 8.5 is not implemented. Add it when OQ-40 defines the anchor field.
  [nit] output_checks.py:575-581: near_duplicate_names flags 'Adenosine diphosphate' / 'Adenosine triphosphate'
    (urea, both levels): 2 of the 4 warnings are false.
  [nit] output_checks.py:594-600 with oq_summary.py:55: if libsbml is missing, sbml_valid is only `info`, and summary
    column 8 then shows 0 although nothing was validated. PLAN 8.8's "second reader" is not implemented.
  [nit] output_checks.py:34: `_actor` imported and unused. README "one or two pathways" for oq_one.sh conflicts with
    RULES section 3 ("ONE pathway"). The 57 artemisinin errors come from one cause; a distinct-molecule count in the summary would read better.

Checked and found sound:
  Boundary: the diff adds only output_checks.py, tests/test_oq_00a_output_checks.py, and RESULT and evidence docs. No existing source file changed. No golden-seam file touched.
  Committed oqkit copy is byte-identical (cmp) to C:/t/vis-runs/oqkit/ for all 10 files. Committed oq-base evidence equals the live run.
  Determinism: sha256 of checks.json, score.json, drawing.json and served.sbml is identical in oq-base and oq-base2 for all four pathways. Findings, counts and groups are sorted. No time, path or float in checks.json.
  The module ran as committed: output_checks.py mtime 22:42 is before both runs (23:01, 23:08), and the worktree is clean.
  Brief's known defects, confirmed by finding: biotin glycogen (names row 5), duplicate steps (#1/#5, #2/#6, #3/#7, transports #0/#1, #2/#3), dethibiotin and KAPA misspelling as two species, 4 transports without transporter; irinotecan liver reactions placed in 'unspecified', 'blood' and 'cell' in the SBML (R1, R3, R6, R7), irinotecan, SN-38 and SN-38G drawn in 3 places but 4-5 SBML species; urea OTC/ARG1/citrulline-transport duplicates, ornithine made in the cytosol and used in the mitochondrial matrix; 0 stated stoichiometry on all four.
  drawing_vs_sbml reads the drawing's places correctly (_node_place equals the SVG data-comp). It maps SBML species to drawn entities by exact name, then by alias, and both spellings fold correctly. "Unspecified" and auto places compare as one unknown place. Transporter places are rightly not compared.
  oq_compare keys findings exactly, lists "only in B (new)" separately and never nets them against fixed ones. A missing pathway gets a "missing in A/B" row.
  Mechanics: oq.sh goes through queue.sh (HOLDER oq-kit, MINGB 4, 3600 s). oq_one.sh uses bounded_run without the lock (light, but it does not check memory). generate runs offline (log: "Resolution DB unavailable (db_not_configured)"). No network or LLM call. Writes go only to out/oq/<label>. Worktree is clean after both runs.
  No production module imports output_checks (only the test). It imports nothing from t2pw.bench.eval_v2 and does not mention eval_v2.
  The score reads the OQ-00b format (molecules with chebi list and aka; steps with stated, complete and source; regulation; pathway_place; must_not_appear). Matching is by ChEBI first, then folded name or aka. A malformed reference (non-dict rows, missing keys) is skipped, not crashed on.

Not checked:
  Test runner log C:/t/vis-runs/logs/oq/OQ-00a-f1.log was still empty (0 bytes, queued) when I finished. EXIT_new, EXIT_vision, EXIT_ruff and BW_EXIT are unknown. I relied on the implementer's oq00a-t3.log (32 passed) only as context.
  score against a real reference (none exists). Also not checked: a generic-Rhea "complete" that lists only the added molecules. Probe 3b shows a correctly completed generic step scores "partial", not "equals" (output_checks.py:962). Decide how generic records are compared once OQ-00b fixes its shape.
  A reference whose `chebi` is a string, not a list: it would be iterated character by character (_Mols.add). Not run.
  The PNGs by eye. The kit with apply_output_stages present.
  Rule slip by me: one read-only Bash call used `cd /c/t/vis-runs/out/oq && sha256sum ...` despite "never cd". It had no side effect. Scratch scripts and outputs are under C:/t/vis-runs/scratch/oq/review-OQ-00a/ (inspect_payloads.py, probe_checks.py, insp.txt, probe.txt); both ran through bounded_run with 0 survivors.
