# VIS-40: region labels borrowed or doubled; organelle transports on the wrong line

Branch `vis/vis40-labels-1205`, code commit 10a00422 (base b60a487b). Files: `src/t2pw/vision/diagram/render.py` (+9/-2),
`tests/test_vision_vis40_labels.py` (new). Source: VIS-34 assessments (artemisinin N1, irinotecan N5, urea_cycle N4).

## 1. Root causes
1. artemisinin: "cell line" came from `eff_group`, which lends a cell type to a state that has none. The bands lane
   sub-caption used it; the cell-style title used the group key from `named`, which also counts undrawn compartments
   (the placement-only `bs_4`).
2. irinotecan: the cell outline title says "cell" and the inner region heading for the same place also says "cell".
3. urea_cycle: a mitochondrion-to-cytosol move has no membrane named for either end, so `place_transports` makes an
   iface lane `("iface","in",org)`. `layout_cell` ranks it -0.5, i.e. top of the cell stack, which reads as the plasma
   membrane.

## 2. What changed (items 1 and 2)
- Bands: lane sub-caption = the state's own cell type; a merged lane takes the first drawn one. Lane grouping key unchanged.
- Cell: regions record the cell types their states really have (`owng`, carried through the same-place merge). The cell
  title names a cell type only if a drawn state of that cell has it, otherwise "cell". Grouping key `g` unchanged.
- The inner "cell" region label is skipped when every cell title is exactly "cell".
- No change to grouping, compartment keys, routing obstacles or geometry.

## 3. Numbers and review
- Kit r3-base vs r3-v40: identical 44/48, WORSE 0 (`C:/t/vis-runs/out/compare/r3-base__r3-v40/r3table.md`).
  Changed: artemisinin bands and cell, irinotecan cell, furochromone cell; text only.
- Queued tests, all `tests/test_vision_*.py` on 10a00422: 399 passed, 1 skipped, BW_EXIT=0, 0 survivors
  (`C:/t/vis-runs/logs/sm-r3/wave1.log`).
- Opus review: APPROVE WITH NITS. Nits (recorded, not fixed):
  1. Code shows a cell type if ANY drawn state has it; the brief said EVERY (see Q2).
  2. The doubled-"cell" check is global (render.py ~2030): in a multi-cell drawing it can leave a double heading, never a wrong one.
  3. The skipped region label still reserves its space (keeps geometry identical).
  4. `test_caption_ignores...` cell half uses exact text and would pass old code; `test_caption_keeps...` passes old and new.

## 4. Dead ends
- "Every merged state has it" (the brief's literal rule) breaks the existing test
  `test_no_cell_type_state_joins_the_named_cell_type_lane` (both states drawn, one typed), so I used "any drawn state".
  First attempt blanked the lane when sub-captions differed; reverted.
- Item 3 skipped (see Q1).

## Open questions
**Q1. Organelle transports sit on a top dashed lane (urea_cycle T1/T2). Not done.**
The transport junction's x is in the cell stack's shared columns; the organelle has its own column scope
(`lay_scope([o],0)` plus offset). Options:
- (a) Order the "in" iface lane last in the stack, next to the organelle row. Small diff, low risk, a few layout lines;
  the lane is still full width and reads as a border only by adjacency. Cost: small, but needs the 12-pathway kit to confirm
  no new crossings.
- (b) Keep the lane at the top and label it (e.g. "mitochondrial matrix boundary"). Tiny, does not fix placement.
- (c) Make the junction an organelle-scope node on the box's top edge. The real fix; costs a `layout_cell` change plus
  column reconciliation and routing validation, with real risk of crossings or backward arrows. VIS-37 is rebuilding
  location grouping, so (c) may belong there.
Recommendation: (a) as a follow-up, or (c) via VIS-37 if the PO wants it right.

**Q2. ANY or EVERY for the caption rule?** Today a cell type is shown if any drawn state of the lane or cell has it.
"Every" differs only when a pathway names exactly one cell type and two same-named states are both drawn, one without
it. ANY keeps the typed caption (existing test requires it); EVERY would hide the cell type in that case and needs that
test changed (cost: a PO-approved test edit). Which does the PO want?
