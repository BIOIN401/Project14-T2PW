VERDICT: APPROVE
Reviewed: oq/OQ-13-drawing-modifiers 2ab0f09a..5808e440 (last code commit 387f4447; 387f4447..5808e440 is docs only)
Findings (most severe first):
  [should-fix, at merge] src/t2pw/clean_model/export/sbml_layout.py:9-14 (module docstring): the branch does not merge cleanly with the
    current oq/integration. `git merge-tree --write-tree oq/integration 5808e440` gives one conflict: the docstring paragraph that VIS-46
    rewrote (e65c331c, 59cd77e4: "never a page-size box") against OQ-13's added regulator sentence. It is the only conflict marker. All code
    hunks merge cleanly.
    Failure scenario: a plain merge stops with CONFLICT in sbml_layout.py. Resolving it by taking either side drops the other side's
    description: VIS-46's compartment rule, or OQ-13's regulator glyphs.
    Fix: keep VIS-46's compartment sentences and insert OQ-13's sentence ("A regulator the drawing draws onto a step ... only its own
    regulators.") after "glyph on that junction.". Then run test_sbml*.py and test_oq_13_drawing.py on the merge result.
  [nit, pre-existing, outside the boundary] src/t2pw/clean_model/export/sbml.py:683-685 (`_modifier` dedupes by species id): a molecule
    stated both as a step's catalyst and as its activator keeps only the catalyst in the SBML core.
    Failure scenario: check B3, R2 with enzyme EnzA plus modifier {EnzA, activator}. The drawing draws an activation line. The layout has
    a speciesReferenceGlyph with role "activator" from r_2. The core r_2 has a single modifierSpeciesReference, EnzA with SBO:0000013. The
    same happens for one molecule stated as both activator and inhibitor: the core keeps the first role.
    No saved study payload has this case. The layout and the drawing agree; only the core loses the role. This is for OQ-70 (SBO terms),
    not this task.
  [nit, outside the boundary] role words that `icls` classifies but `sbo.ROLE_SBO` does not list.
    Failure scenario: check B2. "inactivator" draws as an inhibition bar and gets layout role "inhibitor", but core SBO:0000019 (generic
    modifier). "stimulates" draws as activation and gets layout role "activator", but also core SBO:0000019. The two deliverables agree
    on which molecules modify the step and differ only in how specific the term is. Also for OQ-70.
  [nit] src/t2pw/clean_model/export/sbml_layout.py:209 (`[:1]`): when one molecule is stated on one step with two different non-act/inh role
    labels (two separate "assoc" lines, e.g. "cofactor" and "modulator"), both members' refs pick the first line. The second drawn line
    has no glyph curve in the layout. The core dedupes the species anyway. Cosmetic.
  [nit] RESULT doc and evidence wording:
    - docs/output_quality/results/OQ-13.md:7 and :66 say biotin's "4 identical imports" are "now one step". They are now TWO steps:
      - T1 x2: tr_1 and tr_2, S. aureus extracellular -> cytoplasm.
      - T3 x2: tr_3 and tr_4, from location scl_4 "cell" -> cytoplasm.
      The from-places differ, so leaving them apart is correct under the brief's rule. The remaining duplicate is a state/location
      grouping issue for OQ-50.
    - :112 (open question 2, "Not checked here that every drawn regulator is an SBML modifier") is stale: round 3 checked it.
    - :128 says "13 tests"; the file has 20.
    - evidence/OQ-13/tests-r4.txt shows an empty STATUS block. The log it copies (oq13-r4.log:3) shows
      " M docs/output_quality/results/OQ-13.md": the code tree was clean, but the copy is not faithful.

Checked and found sound:
  - Review 2 blocking finding: resolved, on real data. I ran urea_cycle through `generate()` (svg + sbml, offline).
    - g_layout r_12 has ("activator", "SIRT5 complex") and r_16 has ("inhibitor", "galectin-12 complex"), beside their enzymes' "modifier"
      lines.
    - g2_layout (the view without the lines) has neither, and does not draw those species. That is consistent.
    - Core SBO terms: SBO:0000459 for SIRT5, SBO:0000020 for galectin-12.
    - For every on-step line drawn in each view of all four study runs, I checked that the matching layout has the glyph with the right
      role and species. Missing: 0. Extra activator/inhibitor glyphs: 0. reactions_without_glyph: []. No reaction has more or fewer
      than 1 glyph.
  - Review 2 should-fix ("inactivator" drawn as an activator): resolved. `icls` tests "inactivat" and "deactivat" before "activat"
    (render.py:107). The selfcheck and geometry use the same `icls`, and the test asserts both classes on one molecule. Side effect: an
    interaction_type "inactivation" now also draws as inh. That is a correction (clean_model/vocab calls it negative), and no saved
    payload contains the word (RESULT, not re-verified by me).
  - Review 2 nit (bare-string modifier): resolved. A bare string is treated as a name; a non-string, non-dict entry is listed with
    reason "no name" (test).
  - Review 1 findings: resolved and still hold.
    - `generate._drawing` writes `modifiers_not_drawn` into `<metadata id="t2pw-drawing">`.
    - An entity type the renderer cannot draw is named in that list with its type and is never sent to `inst()`.
    - D-OQ3 counting is closed by the PO, so I did not reopen it.
  - Defect 1, modifiers. drawing_model sends every role other than catalyst/enzyme to `regulators`. `resolve(make=False)` adds nothing,
    so nothing is invented. render draws act/inh with the regulation-interaction look; any other role is a labelled assoc line. Merged
    copies of a step share one line per (molecule, kind), and the line carries every key. The selfcheck checks that each modifier is
    drawn (molecule, step, kind) or is in the hidden list.
  - Defect 2, transports. The merge key is cargo (type, key) plus the drawing compartments of from and to. The opposite direction stays
    separate, and a transport with no cargo never merges. `J.trs` is a copy, so the data is untouched. The step carries the "xN in data"
    note. Each SBML t_N keeps its own glyph and only its own transporters:
    - check B4: 4 identical copies with TransP, TransQ, none, TransP;
    - the study runs: reactions_without_glyph [] in every layout.
  - Defect 3, D-OQ3. REG_DEFAULT_MAX = 12. The threshold works both ways:
    - the tests at 12 and 13 links;
    - check B1: 13 interactions plus modifiers, hidden by default. g_layout has no regulator glyph; g2_layout has all 3, none missing.
    - check B5: 12 interactions plus 1 modifier = 13, hidden by default.
    A regulator that only a hidden link names stays hidden. The selfcheck enforces the default and needs the toggle in both views.
  - The tests test something. By reading the base code:
    - the 12/13 default test fails on base: there is no data-reg-default and the default is hidden;
    - the SBML regulator-glyph test fails without the sbml_layout reg hunk: there are no act/inh refs;
    - the merged-copies test fails if members glyph each other's regulators;
    - test_inactivators fails on base: icls("inactivator") == "act".
  - Edited tests: only tests/test_vision_labels.py::test_same_as_chip_needs_the_same_move. Its old assertion ("same as T1" for identical
    transports) encodes the rule that defect 2 replaces, so the edit is legitimate. No golden-seam file is touched, and none imports the
    changed modules.
  - Boundary.
    - diagram/__init__.py: necessary. After the view swap, `full_view` would otherwise mislabel the view without the links. The only
      reader, layout_metrics, reads view-core and enzyme stats. In my check B6, crossings agree with svg_layout_metrics.
    - generate.py: a one-key addition, required by defect 1 ("named hidden list"; the brief notes the count was never written).
    - sbml_layout.py: the transport `members` line is forced by Keep-true 2. The regulator hunk is forced by RULES §2 (drawing and SBML
      must agree), as review 2 required.
    All three are judged acceptable. The orchestrator should record the boundary extension.
  - Showcase. The crossings increases are explained and the reason holds: the regulation now drawn by default adds lines.
    - enterobactin: 4 -> 11, style cell -> bands. Like for like, base cell had 9 with the links.
    - lipid-a: 12 -> 14. Like for like: unchanged.
    - ent-item6: 2 -> 4. Like for like: unchanged.
    Backward 5/118, overlaps 0/36 and selfcheck 36/36 are unchanged. I took these numbers from the committed evidence and did not re-run
    them.
  - Mechanics: no secret, no cache, no `*quarantine_report.json` in the diff. No new dependency, no network call, no LLM call. No biology
    path is touched.
  - Test set (oq13-r4.log, run on 387f4447, code tree clean): new 20, vision 456 + 1 skipped, sbml 10, vis 149, web 85, BW_EXIT 0, 0
    survivors. It covers every test file that imports the changed modules (drawing_model, diagram, render, selfcheck, generate,
    sbml_layout, layout_metrics).
    The files it leaves out do not need running:
    - test_clean_model_sbml.py, test_clean_model_kgml.py and test_l7_estimate_compartments.py never pass `layout=`, so sbml_layout and
      vision are not reached.
    - test_web_diagram_viewer.py checks templates only.
  - Selfcheck ok on all four served study drawings, with reg_default as follows:
    - biotin: none (no regulation);
    - irinotecan: shown, 8 links;
    - urea_cycle: shown, 4 links;
    - artemisinin: none.
    modifiers_not_drawn is [] on all four.
  - My runs:
    - The check script went through the queue. Holder rv133, BW_EXIT 0, FINAL SURVIVING COUNT 0. Files in
      C:/t/vis-runs/scratch/oq/review-OQ-13-3/: check.py, check.log, check_out.json.
    - A biotin probe (biotin.py) ran through bounded_run, single pathway, 0 survivors.
    - The worktree was not modified except for this file.

Not checked:
  - The merged tree (OQ-13 + current oq/integration). I only built it with merge-tree, which showed the docstring conflict above. No test
    ran on the merge result.
  - The nine showcase pathways were not re-rendered by me. I relied on kit9-*-summary.txt.
  - The toggle in a real browser. I did not open or inspect the PNGs.
  - The claim that no saved payload has an "inactivat"/"deactivat" interaction type or role (RESULT). I did not re-grep for it.
