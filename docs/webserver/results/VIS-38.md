# VIS-38: lines through nodes, enzyme over the wrong step, hops on arrowheads

Branch `vis/vis38-spine-1205` (base b60a487b). Code commits: 486a76a9, 7a4079aa, adaf7239, b3e3ea13.
Files: `src/t2pw/vision/diagram/render.py`, `selfcheck.py`, new `tests/test_vision_vis38_spine.py`. No test edited.
Approved by SM-R3 / Opus review at b3e3ea13. Queued run of all `tests/test_vision_*.py`: 405 passed, 1 skipped, BW_EXIT=0.

## Root causes
1. **Line through a node.** When the router found no way round an edge (boxed in by caption boxes and margins, or past the
   60000-expansion cap), `route_edges` drew a straight or L-shaped fallback through whatever stood in the way
   (urea spine R12 product line through R23 and the sGC line; menaquinone spine; the chlorophyll 2-tier full view).
   `node_edge_overlaps` counted it, selfcheck never looked at geometry.
2. **Nodes on top of each other.** `layout_spine` could pin two nodes on one (layer, row) (menaquinone: chorismate under
   another compound), which boxed the node in and caused (1).
3. **Enzyme beside the wrong step.** In a spine column holding several steps an enzyme could land next to a step it does
   not catalyse (artemisinin CYP71AV1 above R4, ADH1 above R5; urea, lipid-a, irinotecan, sour-taste).
4. **Hops on arrowheads.** `hops_svg` bridged crossings within a few px of an arrowhead.

## What changed
- `route_edges`: a boxed-in edge is retried among the bare node boxes (cap 150000) before any fallback.
- `layout_spine`: never pin two nodes on one (layer, row).
- `own_enzyme_rows` (spine only, only in a column that has the fault): each step's enzymes and stubs form one block, half
  above and half below, blocks stacked around the anchor step, a spare row where an enzyme would touch a foreign step.
- Spine catalysis lines: when the first routing shares a segment with the step's own lines, route again with a cost of 7
  (instead of 3) for the step's own cells and 40 for foreign ones; keep the second routing only if it shares fewer.
- `hops_svg`: no bridge within 22 px of any arrowhead (plain crossing there). Overlay only; paths and metrics unchanged.
- `selfcheck.check_geometry`: FAILS (a) an edge segment through a node box it does not end at (all styles, 3 px rim
  tolerance, ends within 8 px excepted); (b) spine only: an enzyme whose nearest node in its column within 90 px is a step
  it does not catalyse. All 12 pathways x 4 styles pass.

## Numbers (12 pathways, bands/cell/spine, vs base)
- bands and cell: layout metrics identical except hop overlays; chlorophyll auto/bands changed (below).
- Spine crossings: menaquinone 5 to 1, artemisinin 7 to 3, lipid-a 27 to 20, sour-taste 1 to 1, ent-item6 3 to 3, urea 15 to 16.
- `ir_small`, `ir_interactions`, `ir_reaction_transport` render byte-identical to base (auto and spine).
- Kit r3-base vs r3-v38b: identical 8/48 (hop overlays), WORSE 10, all accepted: chlorophyll longest edge 379 to 2737
  (base auto chose a 4267x1424 strip because its 2-tier candidate had a straight line through nodes; the honest 2-tier
  drawing is 2332x1922, 26% less area, and its wrap-return line is the Manhattan minimum); urea spine crossings 15 to 16
  against 10 lines-through-nodes and 8 wrong-step enzymes removed; lipid-a spine longest 1112 to 1356, empty 50 to 53%
  against 14 wrong-step enzymes removed; empty% up on menaquinone, urea, artemisinin spine (extra rows for enzymes).

## Review history
486a76a9 approved with nits but defect 3 (hops, catalysis along product) missing, so 7a4079aa. Its review: the cost 7
applied to every foreign line, so adaf7239 (step-owned cells 7, foreign 40). Queued tests on adaf7239: 3 failures in
`test_vision_diagram.py`, so b3e3ea13.

## What failed / slips
- adaf7239 failed 3 existing tests: (1) `test_noop_loop_and_caption_are_router_obstacles` replaces `route_edges` with a
  5-argument lambda and my 7-argument call raised TypeError; (2) `test_line_bridges_only_where_lines_cross[ir_reaction_transport]`
  node_overlaps 1, and (3) the pinned fixture sha. (2) and (3) had one cause: `own_enzyme_rows` repacked a column selfcheck
  already accepts (own step one row away behind a half-row stub), the spine drawing changed, auto then picked bands (which
  has the same overlap in base). Also the catalysis-apart routing changed that fixture, now gated on a shared segment.
- Rule slip: one `sed -i` on render.py to test the expansion cap, reverted with Edit before any commit.
- Heredoc used with `cat >>` for the test file (not into python); no `python -`/`-c` used.

## Dead ends
- Raising the router expansion cap alone did not fix urea (the nodes were enclosed, not the search exhausted).
- Catalysis-vs-product penalty applied in all styles (40, then 12, then 7) raised crossings in bands/cell
  (irinotecan cell 5 to 7-8, ceramide cell 4 to 5, arte bands 4 to 5), so it is spine only and gated.
- A first `own_enzyme_rows` that moved enzymes only (not whole-row stubs, not loose nodes) aborted on collisions in
  irinotecan and sour-taste; rewritten as ordered blocks.

## Open questions for the product owner
1. **Wrap-return line, chlorophyll (2737 px).** Options: accept (it is the shortest line the wrapped layout allows, less area
   than the strip); or penalise very long edges in `layout_score` (cost: touches the scorer used by every pathway and may
   flip other auto choices); or route wrap-returns through a margin lane (cost: new layout feature).
2. **Catalysis lines along their step's lines in bands/cell** (ceramide cell 2, coenzyme-a bands 2 and cell 2). Fixing costs
   extra crossings in those styles as measured; a follow-up that reroutes only the offending edge could avoid it.
3. **Edge-attribute plumbing** (`e.nodes_all`, `e.apart`) exists only because the existing test replaces `route_edges` by a
   5-argument lambda; a keyword argument is cleaner once that test may change.
4. Taller spine columns (empty% up) are the price of the enzyme-by-its-own-step rule; relaxing the spare row would
   reduce height but let an enzyme touch a foreign step again.
