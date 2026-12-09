VERDICT: CHANGES
Reviewed: oq/OQ-13-drawing-modifiers 2ab0f09a..11dc6c73 (fix round 09e52d5d..11dc6c73, code 7e9a1ede)
Findings (most severe first):
  [blocking] src/t2pw/clean_model/export/sbml_layout.py:183-202 with src/t2pw/vision/diagram/render.py:2848-2850 (geometry `members`): the
    regulation lines OQ-13 now draws onto a step never reach the SBML layout, so the drawing and the SBML picture disagree. The SBML core
    already writes each reaction modifier as a modifierSpeciesReference (sbml.py:738-749, `rec["mods"]`). But `_one` builds species-reference
    glyphs only from edges of kind sub/prod/cat/xin/xout. The new act/inh/assoc edges are in `geometry()["edges"]` but are never indexed in
    `by_j`, and the members carry no regulator list.
    Failure scenario, real data. Urea cycle, served through `generate()` on the committed code (my check, scratch/oq/review2-OQ-13/check.log).
    The SVG's default view draws "SIRT5 complex activates R12" (data-ik rxn_12.m1, class act) and "galectin-12 complex inhibits R16"
    (rxn_16.m1, inh). In the served SBML, layout g_layout puts both species glyphs on the page (name fallback, the per-step reg copies), but
    r_12 and r_16 have no speciesReferenceGlyph for these modifiers. In g2_layout the two species have no glyph at all. A reader of the SBML
    layout sees a box beside R12 with no line to it.
    Hand-made payload (the test file's `payload()`): r_1's Kinase K, citrate and Rep complex likewise have no reference glyph in either layout.
    Before OQ-13 neither deliverable drew these links (consistent). This change makes one draw them and leaves the other without.
    RULES §2 says "the drawing and the SBML must agree". REVIEW item 9 counts this as a finding.
    Fix: in `render.geometry`, give each reaction member `reg=[[entity_type, entity_key, role]]` from `r["regulators"]`. In
    `sbml_layout._one`, index act/inh/assoc edges onto the junction as well. For each member's `reg` ref, take the drawn edge whose node
    `same()`s it and emit `("modifier", e, s)` with `s = by_name(node, rec["mods"])`. Merged copies then each glyph only their own
    regulators, like `enz`; the layout role can stay "modifier" or be activator/inhibitor. The orchestrator must extend the boundary: this
    is not forced by Keep-true 2.
    Test, in tests/test_oq_13_*.py: on the hand-made payload, every modifierSpeciesReference of r_1 whose species is drawn in layout 1 has a
    speciesReferenceGlyph from r_1's reactionGlyph. My `sbml_glyphs()` in scratch/oq/review2-OQ-13/check.py is a ready template.
  [should-fix] src/t2pw/vision/diagram/render.py:105-113 (`icls`) as used by `add_regulators` (render.py:296) and the selfcheck
    (selfcheck.py:369): the role is matched by substring, so "inactivator", "deactivator" and "inactivates" contain "activat" and are drawn
    as an activation arrow. The selfcheck uses the same `icls`, so it cannot catch this.
    Failure scenario (check c3): modifiers [Kinase K activator, Kinase K inactivator] on R2 give one line, class act, data-ik
    "rxn_2.m1 rxn_2.m4". The inactivator is drawn as an activator and merged into the activator's line.
    No saved run has such a role today (all 13 study/legs payloads use only catalyst / activator / inhibitor). The defect is the same
    pre-existing one interactions have ("inactivation" draws as act, while clean_model/vocab.py:34 calls it negative); OQ-13 extends it to
    modifiers.
    Fix: test the negative stems first with "inactivat" / "deactivat" added to the inh list (or reuse clean_model.vocab's sign table). Add
    one assertion.
  [nit] src/t2pw/vision/drawing_model.py:323 `if isinstance(m, dict)`: a modifier written as a bare string (`"modifiers": ["Kinase K"]`) is
    dropped before the loop. It is neither a regulator nor in `modifiers_not_drawn` (check c2). This is pre-existing (the base filter was
    the same), and the schema always writes dicts. Low risk, but it is the one path left where a stated modifier vanishes unnamed.
  [nit] render.py:292: a regulator is always a per-step copy, so a molecule that is also a substrate or product of the step it regulates is
    drawn twice in that place (check c1: beta, R2's substrate and its inhibitor, gets its own extra node). Selfcheck passes and nothing is
    lost. Product inhibition reads better as one node with a bar, but that is a layout choice for OQ-50, not a defect here.

Checked and found sound:
  - Fix-round diff (09e52d5d..11dc6c73, src+tests) touches only drawing_model (import + one condition + reason), generate (one key),
    render.py (two comment blocks) and test_oq_13 (+3 tests). Nothing that review 1 found sound changed.
  - Review-1 blocking 1 resolved. `generate._drawing` writes `modifiers_not_drawn` (name, role, reaction, reaction_payload_index, reason)
    into `<metadata id="t2pw-drawing">`. `_drawing` serves both public drawing formats: serve.PUBLIC_FORMATS svg/html, and generate.py:262
    is the only caller. Urea through the real `generate()`: the key is present in the SVG and in the HTML page, value [] (its two modifiers
    are drawn).
  - The new tests call `G._drawing`, which is what `generate()` calls. Both fail on the round-1 code: KeyError on the metadata key, and
    `regulators != []` for the element collection.
  - Readers of the metadata block (grep of src/, tests/, C:/t/vis-runs/kit, C:/t/vis-runs/oqkit): only test_vision_drawing_model.py:130/197
    (presence only) and oqkit/oq_run.py:102-105 (writes its own copy without the key; reads nothing). No reader breaks.
  - Review-1 blocking 2 resolved: a modifier of a type the renderer cannot draw goes to `modifiers_not_drawn` with "entity type
    element_collection is not drawn".
    - `KIND`'s keys (compound, protein, protein_complex, nucleic_acid) are exactly what `inst()` draws: it returns None only for a missing
      entity or a type not in KIND.
    - `resolve(make=False)` returns only records in dm's entity lists (`absorb` re-points by_name/by_alias), and render's `ent` holds all
      five buckets. So no regulator reaches the `inst() is None` branch; the test asserts `m.skipped == 0`.
  - No import cycle. Each of these, imported first in a fresh `-I` interpreter, imports cleanly, and DRAWN_TYPES is R.KIND (13/13 OK):
    drawing_model; render then drawing_model; diagram; selfcheck; generate; clean_model.export.sbml then drawing_model; sbml_layout;
    layout_metrics; vision.serve; vision.web_routes; web.app; web.worker; service.pathway. By reading: nothing on render's import chain
    imports drawing_model at module level (only lazy imports in generate and sbml).
  - Implementer's two real-data statements are TRUE.
    - ifn_lambda final_mapped.json:4373: "ternary IFNLR1 variant 1/IFNL/IL10RB complex" is a protein_complexes row. "element_collection"
      appears only as the key of `element_collection_locations` (5209-5221).
    - `grep -rl element_collection` over every new1203-out/legs/*/final_mapped.json hits only that file, so no saved run has an
      element_collections bucket. Only the hand-made test covers the case.
  - PO question: the RESULT (Open questions 1) states readings A and B and the case where they diverge (act+inh <= 12 < all toggle links,
    e.g. 5 inh + 10 binds). The applied rule is one sentence next to `REG_DEFAULT_MAX` (render.py:2597-2600).
  - Nits fixed: the enterobactin wording (RESULT 60-64, like-for-like 9 -> 11, chooser reason); the meaning of `data-hidden` at its write
    site (render.py:2822-2823).
  - Merge with oq/integration (VIS-46, OQ-10). `git merge-tree 2ab0f09a 11dc6c73 oq/integration` merges sbml_layout.py cleanly, with no
    conflict markers: OQ-13's `members` line and docstring next to VIS-46's `_auto_boxes`. VIS-46 builds `held` from `sg` (node, species)
    pairs, which a merged transport's members only add to; the "canvas" stat that VIS-46 removed is unused by OQ-13. OQ-13 does not touch
    render.py or the test files on integration; test_sbml_layout's new assertions hold here (every reaction and species glyphed, check c6).
  - Merged transports in the SBML layout (hand-made, 3 identical transports with different transporters, and urea): every r_/t_ reaction
    has exactly one reactionGlyph, `reactions_without_glyph` is [] in both layouts, and no glyph carries another member's transporter
    (`foreign_modifier_glyphs` {}).
  - Hidden view (c5, hand-made):
    - At 12 links: data-reg-default "shown"; the 12 regulator nodes are in view-core and none in view-full.
    - At 13 links: the reverse.
    - viewBox = data-core = the first view's layout; data-full = the other view's layout (818x1028 / 718x528 at 12; 718x528 / 818x1078 at
      13).
    - TOGGLE_JS and CSS swap them correctly.
  - Edge cases:
    - Empty or missing modifier names are listed with reason "no name" (c2).
    - Same molecule with different roles gives one line per kind; activator + inducer share one line carrying both keys (c3).
    - A transport `modifiers` list is not in the payload schema (prompt: transporters only), and drawing_model ignores it (c4).
  - Determinism (urea): `generate()` gives byte-identical SVG, HTML and SBML twice in one process. `_drawing` SVG/HTML and
    `drawing_geometry` give identical sha256 in three separate interpreters, each with its own random hash seed.
  - Urea check-tool claim confirmed.
    - Base: the payload names SIRT5 complex and galectin-12 complex only as reaction modifiers (activator line 15140, inhibitor 15421; no
      interaction). The base code passed only catalyst/enzyme modifiers, so both were drawn nowhere.
    - After: drawn in the default view as rxn_12.m1 act onto R12 and rxn_16.m1 inh onto R16, selfcheck ok.
  - All 16 tests of tests/test_oq_13_drawing.py pass on the committed code 7e9a1ede/11dc6c73. I called them directly in my check script, not
    through the test runner.
  - My run: bounded wrapper through the queue, BW_EXIT=0, FINAL SURVIVING COUNT 0; output in scratch/oq/review2-OQ-13/check.log and
    check_out.json.

Not checked:
  - The implementer's log C:/t/vis-runs/logs/oq/oq13-r2.log did NOT run on the committed code. Its header is "HEAD 09e52d5d" with
    render.py, drawing_model.py, generate.py and test_oq_13_drawing.py modified but uncommitted. The file is dated 23:18:40, the commit
    23:31:08, and tests-r2.txt says "worktree dirty=True".
    - I re-ran only the new test file's 16 tests on the committed code (all pass).
    - The vision (456), SBML (10), vis (149) and web (85) chunks were not re-run on 7e9a1ede. The test runner should repeat them before merge.
  - The post-merge tree (OQ-13 + oq/integration) was not built or tested: compatibility is by merge-tree output and reading.
  - Toggle behaviour in a real browser, and the nine showcase pathways (I relied on the evidence summaries; round 2 reports them
    unchanged from round 1).
