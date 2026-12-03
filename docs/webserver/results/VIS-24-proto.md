# VIS-24 (R0) Prototype layouts: arcs, regions, cyclefan

Branch `vis/r0-proto` (from d84b1a2b). Code: `src/t2pw/vision/diagram/proto.py` (new), small additive hooks in `render.py`
and `__init__.py`, tests in `tests/test_vision_proto.py`. Ask for a prototype by name: `render_svg(ir, style="arcs"|"regions"|"cyclefan")`.
`render_svg(ir)` with no style and the styles auto/bands/cell/spine are unchanged (the sha256 pin test is the proof; see Tests).

## Hooks in existing files (all no-ops for the old styles)
- `render.py`: `PROTO` registry; `layout()` calls `PROTO[style].prep(m)` first and `.layout(m)` after the layering;
  `draw_view` lets an edge carry its own curve (`e.fixed()` returns points and an SVG path, called after the grid snap)
  and asks `PROTO[style].background()` for the region drawing; `m._pw` (pathway name); the legend shows the
  "a -> b compartments a transport joins" row when the layout asks for it.
- `__init__._draw`: a prototype style name short-circuits to `render()`; no prototype is ever auto-picked.

## What each idea does
**arcs.** Main chain on one row (spine pinning), no compartment boxes (chips name a molecule's place when it is not the main
one, as in spine). Side molecules (matched on KEGG id, then name: ATP/ADP/AMP/PPi/Pi, NAD(P)(H), SAM/SAH, FAD(H2), CoA,
H2O, CO2, H+, O2, NH3, GTP/GDP, metal ions) become dashed local copies (same device as the existing "cur" copies) drawn
as quarter curves into/out of the top of the step. Known pairs (ATP-ADP, NADH-NAD+, SAM-SAH ...) share one arch with the
substrate on the left and the product on the right; others get their own small curve. Overlapping arches go to higher levels.
Enzymes hang under their step as a stack. Transport cargo is never turned into an arc (keeps the link to the steps that use it);
a CoA pathway keeps CoA as a main molecule.
**regions.** Each compartment is a rounded box sized to its own columns (a staircase following the flow), spellings of one place
merged (`display_family`), the other spellings listed as "also written: ...". Boxes stack outside to inside. A transport whose
two places have no membrane region sits in the gap between its two regions, on a dashed boundary line, with its transporters
beside it and the "a -> b" caption under it; a transport with a membrane region sits in that region.
**cyclefan.** Cycles (strongly connected parts of the flow, side molecules not counted as links, at least two steps) are drawn as
a circle, nodes in flow order, links as circle arcs, enzymes outside on the radius. Elsewhere rows follow the flow: the steps
that leave a branch point fan out symmetrically around its row, joins sit at the mean of their sources, sources at the row of the
step they feed (no new row per branch).

## Numbers (9 pathways, d1203 inputs; `C:/t/vis-runs/out/R0/proto/metrics.md`)
| idea | crossings | backward | overlaps | selfcheck | empty mean | truncated | currency_main |
|---|---|---|---|---|---|---|---|
| auto (base) | 70 | 24/118 | 0/9 | 9/9 | 50.8% | 6 | 2 |
| arcs | 143 | 4/118 | 2/9 | 9/9 | 33.1% | 12 | 1 |
| regions | 72 | 4/118 | 0/9 | 9/9 | 50.1% | 7 | 2 |
| cyclefan | 180 | 9/118 | 3/9 | 9/9 | 43.9% | 12 | 2 |
Every reaction, transport and participant is drawn in all 27 prototype drawings (selfcheck 27/27).
PNGs (scale 2): `C:/t/vis-runs/out/R0/proto/<idea>/<slug>.png`.

## What I saw (looked at: arcs coenzyme-a, enterobactin, lipid-a; regions enterobactin, coenzyme-a, lipid-a; cyclefan menaquinone)
- **regions is the best of the three.** On enterobactin and coenzyme-a it reads at a glance: where each molecule is, transports as a
  short vertical arrow through the boundary, backward arrows 4/118 against 24 (no snake). Weak spots: global columns leave a huge empty
  stretch inside a wide region whose content is only in a few columns (lipid-a inner membrane); the "also written" line can run over the
  first row of nodes in a narrow-content region (lipid-a); long wires from extracellular sources to the cytoplasm cross the middle.
- **arcs** is clean on single-compartment chains (enterobactin: ATP/PPi arch over R5, ATP/AMP over R6; coenzyme-a, menaquinone) and halves the
  height (empty 33%), but turns multi-compartment pathways into a wall of long vertical wires (lipid-a 89 crossings, 2 node overlaps; chlorophyll 2 overlaps).
  Transports and their cargo copies are scattered because there are no regions to keep them together. Not suited as an auto pick for those.
- **cyclefan**: the circle itself is legible (menaquinone: chorismate <-> isochorismate, the data states R1 and R2 as opposite steps, so it is a real
  2-step cycle) but the ring sits far below the chain and is joined by one long wire; fans look like the base rows when there are no cycles.
  Overlaps 3/9 (lipid-a 5, ceramide 1, chlorophyll 2) come from the fan row walk meeting enzyme stacks. No corpus pathway has a longer cycle, so the
  circle code is exercised by a synthetic 4-step cycle in the test only.

## Limits and dead ends
- No wrapping into tiers (aspect ratio); chlorophyll regions is 5938 px wide.
- Overlaps: arcs 2/9, cyclefan 3/9 exceed the base gate (the hard gate applies to the shipped styles, not to prototypes; they would need a fix before use).
- Truncations 12 in arcs and cyclefan (side copies and chips narrow nodes; label wrap limit 3 lines unchanged).
- Dead end: fixed arcs cannot go through the router (grid snap moves nodes up to 5 px), so curves are computed in a callback after the snap.
- Not done: arcs/regions legend rows of their own (the existing "dashed = local copy" row covers the arcs).

## Tests
Focused (`test_vision_diagram.py`, `test_vision_layout.py`, new `test_vision_proto.py`): 53 passed, BW_EXIT=0, log
`C:/t/vis-runs/logs/vis24-t3.log`. The sha256 pin test passed unchanged (pin active here), so the default output is byte-identical to the base.
Two earlier failures were mine: a test counted rounded corners as arcs, and `test_vision_diagram` reloads `render.py`, which empties the
`PROTO` registry (fixed by `proto.register()` in a test fixture; production never reloads).

## Open questions for the PO
1. Pick regions as the base for R1-R5? Cost: it replaces bands/cell as the main compartment drawing (one new layout, no schema change); the
   sha pin changes then. Alternative: keep bands and port only its boxed look and gap-transport idea (smaller change, same compartment merge).
2. Side molecules as arcs: should they replace the dashed local copies everywhere (also in regions)? Cost: arcs only work when the step has room above it;
   multi-compartment pathways get worse (see lipid-a). Option: arcs inside regions only for the main row.
3. Is a 2-step reversible pair (R1 forward, R2 back) a cycle worth a circle? Option: only rings of 3 or more steps.
