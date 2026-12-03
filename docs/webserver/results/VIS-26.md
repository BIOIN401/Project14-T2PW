# VIS-26 (R2, phase 1): auto choice sees reading direction, repeats, pile-ups and whitespace

Branch `vis/r2-auto` (from d84b1a2b), code commit `ca685719`. Phase 1 = tuned on the BASE drawings (base1203). After R1, R3, R4, R5
merge, phase 2 rebases and re-tunes: the weights are one table, `SCORE_W` in `src/t2pw/vision/checks/layout_metrics.py`.

## What changed
- `svg_layout_metrics` has six new keys (existing keys untouched, so `test_svg_metrics_equal_the_model_metrics` is unaffected):
  `backward_products` (product arrows whose tip is more than 30 px left of their start), `repeated_band_labels`,
  `arrow_pileups` (two product/export arrowheads within 12 px on one node), `empty_cell_share` (200 px grid, 0..1),
  `crossband` (non-transport edge whose ends lie in different bands), `jargon_text` (text with the builder words
  unplaced / auto state / recorded / not stated / organelle boundary). Definitions follow RS-0 `extra.py` / `extra_parse.py` / `ink.py`.
- `layout_score` weights moved into the table `SCORE_W`. New weights: backward 6, repeated band label 4, pile-up 1, empty-cell share 10 (per 100 %),
  crossband 0.5, jargon 1. One old weight changed: `repeated_captions` 0.25 -> 1 (without it, the spine style, which carries the compartment only as a
  caption under each node, beat bands on coenzyme-a by crossings alone).
- `diagram/__init__.py`: the ranking loop is now `candidates()` (a generator of every drawing `_draw` scores); `_draw` takes the minimum.
  The unwrapped drawing (tiers=1) of every style and band order was already always scored; it is now a tested contract. Wrapped drawings
  (2..6 tiers) are still offered only for aspect > 2.5 and compete with the unwrapped one; I did not widen that gate (R5 owns the wrap gate).
- Tests (`tests/test_vision_layout.py`): backward products + pile-ups, band labels + crossband + empty cells + jargon on hand-made SVGs,
  and "every style has its unwrapped candidate". Focused run: 43 passed, BW_EXIT=0, log `C:/t/vis-runs/logs/vis26-t1.log`. The sha256 pin did not move
  (no drawing code changed, only the choice of drawing).

## Eye picks (looked at all four PNGs of each pathway, base1203) and why
| pathway | eye pick | reason |
|---|---|---|
| menaquinone | cell | one left-to-right chain inside the nested cell, 1 crossing, no backward arrow. Bands snakes (4 backward) and repeats "intracellular"; spine tangles the transports |
| enterobactin | cell or bands (tie) | the same layout in both (7 crossings); bands is more compact, cell shows the envelope. Either counts as a match |
| lipid-a | bands | only style where the compartment of each step is visible at a glance; the spine is a 30-product tangle, the cell repeats nine membrane boxes. Still too tall and sparse (64 % empty) |
| ceramide | bands | compartments stacked and readable at page width (2.5:1). Cell is 4.9:1 (tiny), spine is a tangle of long loops. 3 backward arrows into the ER ceramide remain (a real cycle) |
| chlorophyll | bands unwrapped | the 2-tier snake reads right-to-left on the second tier (9 backward) and repeats "plastid"; unwrapped reads one way (but 4.7:1 wide). Cell 5.5:1, spine tangled with lots of white space |
| coenzyme-a | bands | cytoplasm / plasma membrane / extracellular stacked, left to right, 0 backward. The spine has fewer crossings (13 vs 18) but looks like a knot and shows compartments only as small captions |
| sour-taste | bands | seven compartments as rows, transports vertical, 0 crossings. Cell crosses its own title with lines; spine is a pile of stacked rows |
| furochromone | cell | reads left to right as one picture; the base picks the wrapped bands snake with a repeated "unplaced" band. Spine has a tangle at R2/R10 |
| ent-item6 | cell or bands (tie) | as enterobactin |

## Per-pathway scores of every candidate
All 117 candidates (style x order x tiers 1..4) with the final weights are in `docs/webserver/evidence/VIS-26/candidates.md`
(raw metrics: `enum1.json`, produced by `enum.py`; `tune.py` recomputes the pick for any weight table and prints the match count).
Auto pick (lowest score) per pathway with the final weights:

| pathway | auto pick | score | next best other style | eye |
|---|---|---|---|---|
| menaquinone | cell/flow/1 | 47.8 | bands/flow/1 68.1 | cell: match |
| enterobactin | cell/flow/1 | 71.4 | bands/flow/1 78.0 | tie: match |
| lipid-a | bands/anat/1 | 233.2 | | bands: match |
| ceramide | bands/flow/1 | 105.5 | cell/flow/1 164.2 | bands: match |
| chlorophyll | bands/anat/1 | 102.0 | bands/anat/3 snake 115.3 (91.3 under the old weights) | bands unwrapped: match |
| coenzyme-a | spine/flow/1 | 110.9 | bands/flow/1 118.8 | bands: **miss** |
| sour-taste | bands/flow/1 | 35.9 | | bands: match |
| furochromone | cell/flow/1 | 65.9 | | cell: match |
| ent-item6 | bands/flow/1 | 57.0 | cell/flow/1 58.2 | tie: match |

Auto matches the eye on **8 of 9**. The pick stays at 8/9 for backward weight 4..8 and crossings 2..3 (checked offline with `tune.py`), so the table is not on a knife edge.

## Totals, base1203 -> vis26-1 (auto style; kit compare, `evidence/VIS-26/table.md`, `summary.txt`)
| metric | base | now |
|---|---|---|
| crossings | 70 | 63 |
| backward product arrows | 24/118 | **4/118** (ceramide 3, lipid-a 1) |
| node overlaps | 1/36 | 1/36 |
| selfcheck | 36/36 | 36/36 |
| empty-cell share (mean) | 50.8 % | 53.1 % |
| jargon hits | 14 | 10 (fewer because furochromone left the "unplaced" band drawing; R1 removes the rest) |
| truncated labels | 6 | 6 |
| currency on main row | 2 | 2 |

Backward arrows fell from 24 to 4. The 4 left are inherent to the chosen unwrapped drawings (a cycle returning into ceramide; one lipid-a loop).
Chlorophyll and coenzyme-a got much wider (6138 and 2801 px): the price of not snaking. That is why `empty` rose 2.3 points.

## What I looked at
New PNGs of chlorophyll auto (unwrapped bands: one direction, but 12276 px wide, small at page width) and coenzyme-a auto (spine, knotted: the one
pathway where the pick still disagrees with my eye). Before/after pairs: `C:/t/vis-runs/out/VIS-26/`.

## What failed / dead ends
- `queue.sh` waited on a foreign container (`research-platform-backend`, another project) for up to an hour. I ran the same jobs through `bw.sh` (heavy lock + RAM gate + bounded wrapper), same as `queue.sh` minus the docker wait. Stopped my own waiting queue by PID.
- Raising the crossing weight or lowering it did not fix coenzyme-a (spine and bands move together); only `repeated_captions` helped other pathways, not this one.
- The wrap gate (aspect > 2.5) is untouched. A wrap is never better than the unwrapped drawing on these 9 once backward arrows cost 6 each.

## Open questions for the PO
1. **coenzyme-a: spine (13 crossings, compartments as captions) or bands (18 crossings, compartments as rows)?** My eye says bands; the numbers say spine by 8 points. Option A: add a "compartment shown only by caption" penalty for the spine style when a pathway has transports (a style-level term, about 10 points; costs: it will also disfavour the spine on pathways where it is the best picture, e.g. single-compartment ones, so it must be gated on transport count). Option B: accept the miss (8/9 meets the target). Cost of A: one more weight to re-tune in phase 2.
2. **Is 4.7:1 acceptable for chlorophyll?** Unwrapped is easier to follow in direction but needs scrolling. If you want a width cap, R5's wrap (with a visible connector instead of an implicit snake) is the real fix; I did not widen the gate.
3. Ties (enterobactin, ent-item6, cell vs bands): I counted either as a match. If you want cell for every bacterial envelope pathway, say so and I will weight the "membrane inside the cell" structure.
