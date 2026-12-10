VERDICT: CHANGES
Reviewed: oq/OQ-13-drawing-modifiers 2ab0f09a..09e52d5d (code commit d68f83ca)

Findings (most severe first):

  [blocking] src/t2pw/vision/drawing_model.py:326-332 (with src/t2pw/vision/generate.py:167): the named list of modifiers that are not drawn
    never leaves memory. `report["modifiers_not_drawn"]` is now a list of names, but the only producer of the delivered SVG,
    `generate._drawing`, writes `unresolved_names`, `location_merges`, `merged_by_*`, `actors_not_proteins` and `merged_named_rows` into
    `<metadata id="t2pw-drawing">` and not this list. Nothing else in src/ reads it (grep: only drawing_model.py and the new test), and the
    selfcheck cannot see it. Brief item 1 requires that nothing the payload states about a step is dropped "without appearing in the drawing's
    named hidden list"; today it is dropped from the drawing and named nowhere a reader or a check can reach.
    Failure scenario: a reaction with `modifiers: [{"entity": "sorafenib", "role": "inhibitor"}]` whose entity row was removed upstream (the
    kept payload has no "sorafenib") draws the step with no inhibitor, and the served SVG/HTML says nothing about it (before this change: a
    count, also unwritten; so no regression, but the required behaviour is not met).
    Fix: add `"modifiers_not_drawn": rep["modifiers_not_drawn"]` to `meta` in `generate._drawing` (one line; needs the boundary extended to
    `vision/generate.py`, which the implementer already asked for, RESULT open question 2) and one assertion in tests/test_oq_13_*.py that the
    generated SVG's metadata names "Ghost protein".

  [blocking] src/t2pw/vision/drawing_model.py:326 with src/t2pw/vision/diagram/render.py:292-295: a modifier that resolves to an
    `element_collection` vanishes silently. `resolve(name, "interaction", ...)` may return an element_collection (`_ORDER["interaction"]`
    ends with it, and a hint or a single candidate returns it directly), so the modifier is appended to `r["regulators"]` and not to
    `modifiers_not_drawn`. In the renderer `inst()` returns None for it (`KIND` has no element_collection), `add_regulators` only does
    `m.skipped += 1` (never reported anywhere in src/), so the link is neither drawn, nor in `data-hidden`, nor in the drawing report.
    Only the selfcheck would notice, and the selfcheck runs only in tests. Real payloads do carry element collections (e.g.
    `ifn_lambda/2026-12-04_2229/.../final_mapped.json`: "ternary IFNLR1 variant 1/IFNL/IL10RB complex").
    Failure scenario: `modifiers: [{"entity": "ternary IFNLR1 variant 1/IFNL/IL10RB complex", "entity_type": "element_collection",
    "role": "activator"}]` with that name present only in `element_collections` gives a drawing with no activator link and no entry in
    any list. Fix (inside the boundary): in drawing_model, when the resolved entity's type is not one the renderer draws (protein,
    protein_complex, compound, nucleic_acid), append it to `modifiers_not_drawn` with reason "entity type element_collection is not drawn"
    instead of to `regulators`; add that case to the test. (The same `inst() is None -> m.skipped` path exists for interactions and
    reaction members since before this change: pre-existing, outside this task, reported here only.)

  [should-fix, product-owner question] src/t2pw/vision/diagram/render.py:2801 (`shown = mh.reg["edges"] <= REG_DEFAULT_MAX`): what is
    counted against 12 is every link the toggle hides: activation, inhibition, "binds / acts on" (assoc), "enz" interactions, and the new
    reaction modifiers including labelled non-act/inh roles (e.g. "cofactor"). D-OQ3 as written in RULES.md section 2 and PLAN.md says
    "Regulation links (activation, inhibition) are drawn by default when a pathway has 12 or fewer of them". The implementation is the
    stricter reading (hides more often; never puts more than 12 toggle lines in the default view) and is coherent with the one all-or-nothing
    toggle and its existing count line. The readings diverge only when act+inh <= 12 < all toggle links; e.g. 5 inhibitions + 10 binding
    interactions: D-OQ3 literal draws, this code hides. None of the 13 pathways I checked hits the divergence (enterobactin 3 inh + 8 binds =
    11; irinotecan 8; lipid-a 6; ent-item6 4; urea_cycle 4; coenzyme-a 2). Activator/inhibitor reaction modifiers counting is right under
    either reading. Needs a PO ruling; not a merge blocker. The implementer raised it (open question 1).

  [nit] docs/output_quality/results/OQ-13.md:40-41: "Not a layout change; the links were hidden before" is only half the story for
    enterobactin. Like-for-like (both views with the 11 links drawn), base cell view-full had 9 crossings; the new default is bands with 11,
    because the chooser now scores the shown view and bands scores 88.61 vs cell 95.79 (narrower: 1628 vs 2181 px). The RESULT should say so.

  [nit] render.py:2819: `data-hidden` now means "the keys the hiding view omits" even when the default view draws them. Documented in the
    docstring and only the selfcheck reads it, so harmless; a consumer that reads it as "hidden by default" would be wrong.

Ruling on src/t2pw/vision/diagram/__init__.py (outside the brief's boundary): necessary and harmless; extend the boundary.
  Necessary: without it, `diagram_metrics` would report under `full_view` the numbers of `m.full`, which for <= 12 links is now the view
  WITHOUT the links, i.e. a mislabelled value. Harmless: grep of src/, tests/, C:/t/vis-runs/kit and oqkit finds no reader of `full_view`,
  `hidden_links`, `other_view` or `reg_default` except the new test; `layout_metrics.measure_run` (the one src caller) reads only
  `enzyme_links*`; tests/test_vision_diagram.py:37 reads style/drawings/W. The `drawing_geometry` hunk is a comment only;
  `sbml_layout.layout_el` and VIS-46 handle `g["full"]` as "the second view" and do not depend on which one it is.

Checked and found sound:
  - Boundary: every changed file is in the brief's boundary except `diagram/__init__.py` (ruled above); `sbml_layout.py` change (one line,
    `members` for transport junctions) is forced by Keep-true item 2: without it a merged junction would glyph only its first transport.
  - drawing_model: only the reaction-modifier block, the report init and the new `regulators` key changed. Catalyst/enzyme rows still become
    enzymes; activator/inhibitor (any case: `_actor` lowercases, `icls` substring-matches inhibit/repress/suppress, activat/stimulat/induc)
    become act/inh links; other roles and role-less modifiers become labelled links; nothing is invented (`make=False`); duplicates deduped
    on (type, key, role). Real study roles are only "catalyst", "activator", "inhibitor" and the payload shape (`entity`, `entity_type`) is read.
  - Modifier that is also the catalyst: drawn both as enzyme and as regulation link (separate node suffixes); nothing lost.
  - Reaction merged with an identical one whose modifiers differ: `add_regulators(r, J0, ck)` adds the copy's regulators; same molecule and
    kind share one line carrying both keys (data-ik "rxn_1.m2 rxn_3.m1"); different kind gets its own line; selfcheck splits data-ik.
  - Transport merge key: cargo entity_type + entity_key + drawing compartment of from- and to-state (the real place, not the state key);
    direction kept (opposite move separate, tested); no-cargo transports never merge; transporters of every copy kept (trn_ents/pills);
    `J.trs` is a copy, data untouched (tested); tooltip lists transporters; data-k lists every key; procs/hover consistent with reaction merge.
  - SBML: `geometry()` gives each merged transport a member; `sbml_layout._one` makes one reaction glyph per member, each picking only its
    own transporter modifiers via `rec["mods"]`; `reactions_without_glyph` is [] before and after on all four study pathways (evidence files)
    and the new test asserts every t_N has a glyph. Only sbml_layout reads geometry `members`/`payload_index` (grep).
  - VIS-46 compatibility: VIS-46 derives compartment glyphs from `sg` (node, species) pairs; a merged junction's members add refs to the
    same nodes and species, deduped by `sg`; no shared variable or stat key (VIS-46 removed "canvas", OQ-13 never uses it). Compatible.
  - Toggle both directions: CSS hides view-full unless `.show-reg`; TOGGLE_JS toggles `show-reg` and sizes from data-full/data-core, which
    now hold the other/first view; legends say "Showing all N ... / Hide" on the drawing view and "N ... hidden / Show" on the hiding view
    (tested both ways). No other consumer of view-core/view-full/show-reg/data-reg-default in src/ or tests (grep); the web layer has none.
  - Style chooser: `candidates()` scores `svg_layout_metrics(svg)`, which reads view-core = the view the reader sees first. Correct now.
  - Regulators only reachable through a hidden link stay hidden (`hide_regulation` drops nodes with only REG_KINDS edges; reg nodes have a
    per-step suffix) - tested at 13 links.
  - No-worse check (I measured both views of the stored SVGs myself, scratch/oq/review-OQ-13/views.py through bounded_run, 0 survivors),
    comparing like with like (view with the links): lipid-a 14 -> 14, ent-item6 4 -> 4, irinotecan 7 -> 7, urea_cycle 6 -> 8 with 2 new
    modifier links and 2 transports merged, enterobactin 9 (cell) -> 11 (bands, better score), biotin 2 -> 0 (merged imports, edges 27 -> 23),
    artemisinin 0 -> 0. Every increase in the default view comes from links D-OQ3 now requires drawn. I looked at enterobactin base auto,
    after auto (bands) and after cell, irinotecan after and urea_cycle after: all readable, regulation links correct (urea: SIRT5 complex
    activates R12, galectin-12 complex inhibits R16; T1 "x2 in data"); a reader is not worse off: the base reader had to click to see these
    links and then got a drawing laid out for the other view. The reason holds for every pathway; no blocking regression.
    (Irinotecan's long inhibitor lines run to separate enzyme copies because interactions are drawn to non-catalyst instances; pre-existing,
    visible in the base view-full too; OQ-50/OQ-60 territory.)
  - Edited test test_vision_labels.py::test_same_as_chip_needs_the_same_move: exactly the old "identical transport -> same-as chip" rule; the
    `diff` half is unchanged; nothing else weakened. A transport same-as chip is now effectively unreachable (the chip signature needs equal
    cargo name + places, which after drawing_model's name fold means the same move, which now merges); reactions keep it (direction differs).
  - Tests fail on base: test_modifiers_... (no `regulators` key, `modifiers_not_drawn` is an int), test_identical_transports_... (three T
    junctions, no x3), test_regulation_..._(12, shown) (no data-reg-default, core view has no links).
  - Selfcheck: modifier drawn (molecule, step, kind) or in hidden list; merged transport note and every transporter; default matches rule;
    both views have the toggle; hidden keys may now be reaction modifiers.
  - Mechanics: no cache, secret or *quarantine_report.json in the diff; no new dependency; no network or LLM call; golden-seam files untouched.
  - Test runner log C:/t/vis-runs/logs/oq/OQ-13-f1.log on 09e52d5d: new 13 passed, vision 456 passed 1 skipped (= base), sbml 10, vis 149,
    web 85 passed, BW_EXIT=0, FINAL SURVIVING COUNT 0.
  - RESULT doc: matches the diff, lists the edited test with old/new assertion, the boundary extensions and the unverified points (nit above).

Not checked:
  - The post-merge tree (OQ-13 + VIS-46) was not built or tested; compatibility is by reading both diffs.
  - Toggle behaviour in a real browser (no test clicks the button); judged from CSS + TOGGLE_JS.
  - Showcase pathways other than enterobactin, lipid-a, ent-item6 and coenzyme-a were not opened (their crossings are unchanged per the kit).
  - I did not render a payload with an element_collection modifier; the second blocking finding is by reading `resolve`/`_ORDER` and `KIND`/`inst`.
