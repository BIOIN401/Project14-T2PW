# OQ-00a: the check kit

Branch `oq/OQ-00a-check-kit`, base `2ab0f09a`. Code and tests in commit `1ae564eb`; this record and the evidence in the docs commit after it.

> Review 1 (CHANGES) was answered in code commit `12155915` and the docs commit after it: see "Review 1 response" at the end. Where the sections below
> say "one passing and one failing payload per check" or "no payload-vs-drawing error", the "Review 1 response" section is the true statement.

## What was built

| piece | where |
|---|---|
| checks module (pure functions: `model_vs_drawing`, `drawing_vs_sbml`, `names`, `invariants`, `score`, `load_reference`, `run_all`) | `src/t2pw/vision/checks/output_checks.py` (new, no existing source file changed) |
| focused tests, 32, one passing and one failing payload per check | `tests/test_oq_00a_output_checks.py` |
| kit (outside the repo) | `C:/t/vis-runs/oqkit/`: `oq.sh`, `oq_inner.sh`, `oq_run.py`, `oq_shoot.py`, `oq_summary.py`, `oq_compare.sh`, `oq_compare.py`, `oq_one.sh` (no heavy lock, for one or two pathways while developing), `runs-study.tsv`, `README.md`. A copy is in `evidence/OQ-00a/oqkit/` |
| output | `C:/t/vis-runs/out/oq/<label>/` (see the README); base run `oq-base`, repeat `oq-base2` |

## Result of the base run (`oq-base`, unchanged code at `2ab0f09a`)

Every pathway: `summary.md` in `evidence/OQ-00a/oq-base/`. Totals: drawing vs SBML 98 errors, duplicate steps 10, place gaps 9,
place labels 4, names 8 errors, no payload-vs-drawing error (33 warnings: entities no step uses), SBML libsbml 0 errors, layout glyphs complete.

| known defect | caught | number (checks.json) |
|---|---|---|
| biotin "glycogen" name | yes | `names` error: displayed 'glycogen', paper's name 'biotin' (1); `invariants:duplicate_step*` text also shows 'glycogen' |
| biotin duplicate steps | yes | `invariants:duplicate_step` 5 errors (3 reactions BioF, BioA, BioD; 2 transport pairs), `duplicate_step_main` 2 warnings |
| biotin "dethibiotin" beside "dethiobiotin" in SBML | yes | `drawing_vs_sbml` 2 errors (also the KAPA misspelling), `near_duplicate_names` 2 warnings, `names` 2 warnings (species no row declares) |
| biotin transports without transporter | yes | `transport_without_transporter` 4 |
| irinotecan drawing and SBML disagree on the place of the liver reactions | yes | `drawing_vs_sbml` 36 errors: substrates, products, catalysts of r_1 to r_8 drawn in liver, SBML in "unspecified location", blood or cell |
| irinotecan one drawn molecule is several SBML species | yes | irinotecan drawn in bile, gut lumen and liver, "the SBML has 5 species of it" (and 4 for two more molecules) |
| urea duplicate steps | yes | `duplicate_step` 3 errors (OTC, ARG1, citrulline transport), `duplicate_step_main` 2 warnings (NAGS, CPS1) |
| urea ornithine made in cytosol, used in the mitochondrial matrix, no transport | yes | `place_gap` on "molecule ornithine": used in 'mitochondrial matrix (hepatocyte)' and 'mitochondrial matrix', made only in cytosol (3 findings: stellate-cell cytosol, matrix of the hepatocyte, matrix; the SBML repeats them) |
| zero stated stoichiometry, all four | yes | `stoichiometry_not_stated` 0 of 27 (biotin), 28 (irinotecan), 87 (urea), 25 (artemisinin) |

Not asked for but found: artemisinin has 57 `drawing_vs_sbml` errors (drawn in "glandular trichomes", SBML species in "cell",
"cell line" or "unspecified location"); each pathway has one place label no quote supports (`place_label`: biotin state
"extracellular" shown as "cell", urea "liver", irinotecan "cell", artemisinin "glandular trichomes").

Two kit runs on one tree: `checks.json` byte-identical for all four pathways (`cmp`, and `compare-oq-base-vs-oq-base2.md`).

## Decisions I took (the brief left them open)

- `kept` (the strict-quarantine result the drawing and SBML are built from) is a separate input to the checks; `payload` is the final payload after the stages.
  A row in the payload but not in `kept` is an error "dropped before drawing".
- A transport's source place is not a "use" for `place_gap`: it is the movement itself. Without this, an imported molecule that is also made inside the cell was flagged.
- A transporter's own place is not compared between drawing and SBML (the drawing puts it on a membrane pill that depends on the style).
- Currency molecules are exempt from `place_gap`. Unknown places are a wildcard.
- `duplicate_step` (error): same substrates and products and place. `duplicate_step_main` (warning): same after cofactors are ignored.
- Balance is `info` only: stoichiometry is not stated anywhere yet, so every step counts each molecule once.
- `names` compares the displayed name with the row's `raw_name` (the paper's name) and the names the mapped record carries. SBML species no entity row declares is a warning.
- `score` is taken on `kept`. Names shown in the drawing and the SBML count for `must_not_appear`.
- `apply_output_stages` is imported defensively in `oq_run.py`. In this tree it does not exist: `stages.json` says `applied: false`.

## Open questions

1. The renderer has no named list of hidden entities (PLAN item 2 mentions "the drawing's named hidden list"). The check reports an entity no step uses as a
   warning ("not drawn"); 33 in the base run. A hook in `render.py` or `drawing_model.py` that names them would turn these into an exact check. Not done (boundary).
2. Reference file format: the check reads the shape of the OQ-00b brief (`molecules`, `steps[].stated/complete`, `regulation`, `pathway_place`, `must_not_appear`).
   `score` could not be run on real data because no reference exists yet; it is tested on a tiny hand-made reference only. A real reference may expose mismatches in
   matching (place wording, enzyme names).
3. `completion` has one bucket the brief does not name: `partial` (the step matches the reference but misses completed participants, none wrong).
4. The place names "cytosol" and "cytosol (hepatocyte)" are different places to the check (the drawing draws them as different states). Some urea `place_gap` findings
   come from that split; whether they are one place is a data question.

## What I did not verify

- `score` on a real reference (none exists). - The kit with `apply_output_stages` present (OQ-02 not in this tree).
- The PNGs by eye (they are written; I did not view them). - The full SMOKE suite (only the new focused file ran: 32 passed).
- The kit on any run other than the four study runs.

## Rule slips

None that changed anything. One scratch file (`imp.py`) was created with a heredoc into `cat`, not into python.

## Review 1 response

Review: `evidence/OQ-00a/review-1.md` (CHANGES: 3 blocking, 6 should-fix, 4 nits). Fix round: code and tests in `12155915` (continued from uncommitted work of an earlier
worker session, which I read line by line, kept, and completed), then `a3e1f41f` and `44666899`: together one added comment line (the PLAN 8.5 TODO), no logic. The two kit runs
were made on `12155915`; the focused tests ran on both `12155915` (pytest-focused-2.txt) and the head `44666899` (pytest-focused-3.txt), 65 passed each. Kit changes in `C:/t/vis-runs/oqkit/` (copy in `evidence/OQ-00a/oqkit/`, byte-identical).
Focused tests: 65 passed (was 32), `evidence/OQ-00a/pytest-focused-2.txt`, 0 surviving processes. Kit runs on the committed tree: `oq-base5`, `oq-base6`
(`evidence/OQ-00a/oq-base5/`, `compare-oq-base5-vs-oq-base6.md`: `checks.json` byte-identical for all four pathways; `compare-oq-base-vs-oq-base5.md`: what the fix round changed).

| review item | what was done |
|---|---|
| blocking 1: model_vs_drawing trusted the renderer report | New `_step_participants`: for every payload reaction it resolves inputs, outputs, enzymes and ALL modifiers, for every transport the cargo and transporters, through the alias names of the drawing-model pointers, and reports an error for a name that is on no matching drawn step (left, right, enzymes, regulators, transporters), in no interaction and in no named not-drawn list (a name in the report's list is a warning). Result on real data: urea_cycle now has 2 errors, 'SIRT5 complex' (reaction #11) and 'galectin-12 complex' (reaction #15); no SVG contains either, the payload and the SBML do. The two old "no step uses it" warnings stay and are true. Tests: activator and inhibitor and role-less modifier dropped by the drawing are errors; a modifier named in the report is a warning; a regulator drawn on the step passes. |
| blocking 2a: "not anchored" without the label | `score` returns `not_anchored` only when the payload step says so (`completion.source` none / not anchored) or the reference has no usable completion; otherwise `incomplete` (new bucket, not counted ok). Generic Rhea records are compared as stated molecules plus the concrete ones the record adds (`equals`, not `partial`, when right). Tests: completes nothing against a reference completion is not ok; labelled step is ok; right completion equals; generic record equals; wrong added participant counted; unverified completion not compared. |
| blocking 2b: `wrong` forced empty | The `if ref_n else []` guards are gone for participants, enzymes, transporters, places and regulation. Tests: invented regulation link against `"regulation": []` is wrong; place and transporter the reference does not list are wrong. |
| blocking 3: a re-run kept the old result | `oq_run.py` clears every file it writes (`clear()`), also for a pathway that raises, and removes `run.json`, `shoot_jobs.json`, `summary.md` at the start; `oq_summary.py` and `oq_compare.py` give `error.txt` precedence: a FAILED row without numbers, and NOT COMPARED, never "byte-identical". Not covered by a pytest (kit code); I did not provoke a failing pathway in a re-run, so this is read, not run. |
| should-fix: names ignored `resolved_name` | `_carried_names` adds `mapping_meta.resolved_name`. Urea 'Adenosine triphosphate', 'Adenosine diphosphate', 'Water' no longer errors (3 false errors gone; each equals the row's resolved_name and the paper's name is a synonym). biotin 'glycogen' is still caught. The 4 urea renames that rest on `db_row.name` only now say "is a database name, not the paper's name, and not a name or synonym its mapped record carries". Test: resolved name passes, another name fails. |
| should-fix: place_gap over-counts transport destinations | A transport destination is a source only when the molecule is available at the transport's origin (`_carried`: made there, or itself brought there, transitively); a molecule no reaction makes is never flagged. Same for the SBML level (transport reactions read as movements). Irinotecan's two false place_gap errors are gone. Tests: export from the place of use is no gap; a transport from where the molecule is not does not close the gap; a transport that does close it. |
| should-fix: place_label | A state's place counts as stated when its own quote, any state's or location's evidence, or the paper text (the kit passes it in) names it; `cell` stays flagged. Urea 'liver' (130 mentions) and artemisinin 'glandular trichomes' (4) no longer errors. Biotin 'extracellular' shown as 'cell' and irinotecan 'blood state' shown as 'cell' stay errors. Tests: nobody states it fails; paper or another state's evidence passes; default `cell` stays flagged; marked default passes. |
| should-fix: weak and missing failing tests | Rewrote the two-species test (clone named as a synonym of the drawn row, asserts "is 2 SBML species"). Added failing cases for: role mismatch and absence in the SBML, a step missing on either side, a regulation link in only one, a node with no entity, a junction with no process, process-count mismatch, duplicate transport, repeated row, unbalanced step (and its passing twin), SBML-level place_gap and transport_same_place, the withheld transport driven through the real drawing model (not a mocked report). |
| should-fix: HEAD.txt at queue time | Written by `oq_inner.sh` when the job starts. |
| should-fix: RESULT claims | Corrected here and in the note at the top. The 33 warnings are now 31 protein rows behind complexes and the 'Unknown' placeholder (F8), plus the two SIRT5 and galectin-12 warnings, which are matched by 2 errors. |
| nit: duplicate_step_main only a warning, "share an anchor" | Not changed. Cofactor-only differences stay a warning (urea CPS1 #1/#7, NAGS #0/#6 appear in `checks.json` at warning level, not in summary column 5). **TODO, labelled in the module:** PLAN 8.5 "share an anchor" needs OQ-40's anchor field, which does not exist yet. |
| nit: near_duplicate_names false positives | Names that differ only by a group count (mono/di/tri...) and names whose rows carry different ChEBI ids are not flagged: ADP/ATP gone. |
| nit: libsbml missing read as 0 | The `sbml_valid` info now says "NOT validated"; the summary cell says "not validated (libsbml missing; second reader N, layout M)". PLAN 8.8 second reader: implemented, `_sbml_structure` (ElementTree only: not well-formed XML, duplicate or empty ids, species in a compartment that does not exist, reactions that name a species that does not exist), reported as `invariants:sbml_structure` (error). It is small (about 30 lines), inside the boundary. It does not replace libsbml: it checks references, not units or SBO. Tests: clean SBML passes with libsbml stubbed missing; a dangling species and a dangling compartment fail. libsbml itself was present in every run (0 errors, all four). |
| nit: unused `_actor`; README "one or two pathways" | `_actor` is used now. README says ONE pathway at a time, no lock, no memory check. Summary column 3 shows the number of distinct molecules next to the error count (artemisinin: 57 errors, 18 molecules). |

### Known defects, on `oq-base5` (committed tree `12155915`)

| defect | reported | where in `checks.json` |
|---|---|---|
| biotin 'glycogen' name | yes | `names` 1 error (row 5), also inside the duplicate-step texts |
| biotin duplicate steps | yes | `duplicate_step` 5 errors (#1/#5, #2/#6, #3/#7, transports #0/#1, #2/#3); `duplicate_step_main` 2 warnings |
| biotin 'dethibiotin' beside 'dethiobiotin' | yes | `drawing_vs_sbml` "is 2 SBML species: 'dethibiotin', 'dethiobiotin'", `near_duplicate_names` (sbml species) |
| biotin transports without transporter | yes | `transport_without_transporter` 4 (warning). It reports what the payload carries; "although Stage 1 names BioY" is not checked, the kit does not read Stage 1 |
| irinotecan liver reactions placed differently | yes | `drawing_vs_sbml` 36 errors (drawn 'liver', SBML 'unspecified location' or 'blood' or 'cell') |
| irinotecan one drawn molecule several SBML species | yes | irinotecan: drawn in 3 places (bile, gut lumen, liver), 5 SBML species (those and blood, unspecified location); SN-38 and SN-38G 4 each |
| urea duplicate steps (cycle more than once) | yes | `duplicate_step` 3 (OTC #2/#8, ARG1 #5/#10, citrulline transports #0/#1), `duplicate_step_main` 2 |
| urea ornithine made in cytosol, used in the matrix, no transport | yes | `place_gap` molecule ornithine, 3 findings |
| all four: zero stated stoichiometry | yes | 0 of 27, 28, 87, 25 participant references |
| all four: no cofactors against the reference | not measurable | no reference file exists yet (OQ-00b); `score` says "no reference" in every row |

### Hand-check of the errors this fix round changed (against payload, SVG and SBML of `oq-base5`)

Checked 24, wrong 0. 2 new model_vs_drawing errors (SIRT5, galectin-12: in payload and SBML, 0 hits in all four SVGs); 3 removed names errors (resolved_name equals the
displayed name); 4 names errors kept with the new wording (each displayed name is the row's `db_row.name`, not carried names); 2 removed irinotecan place_gap errors
(no reaction makes irinotecan; it is exported liver to bile and gut lumen); 2 removed place_label errors (paper text); 2 removed near-duplicate warnings (ChEBI 15422 and
16761); the 7 remaining urea place_gap errors (arginine in the macrophage, citrulline in 'cytosol', glutamate made only in the matrix by reaction 23 and used in the
cytosol by reaction 20, ornithine in three places; the check treats 'cytosol' and 'cytosol (hepatocyte)' as different places, open question 4); 2 remaining place_label
errors ('cell' for biotin's 'extracellular' and irinotecan's 'blood state'). Not hand-checked: the 36 irinotecan and 57 artemisinin `drawing_vs_sbml` errors (review 1 checked
a sample of them, 0 wrong); the other `duplicate_step` errors.

### Not verified, and open

- `score` on a real reference (none exists). The generic-record rule rests on the OQ-00b brief's text, not on a real reference.
- A re-run into an existing label after a pathway failure (blocking 3) was not provoked.
- The kit with `apply_output_stages` present; the PNGs by eye.
- Open question for the owner of OQ-00b/OQ-40: how a generic completion record and the "not anchored" label are written in the payload. The check reads `completion.source` of "none" or "not anchored".
