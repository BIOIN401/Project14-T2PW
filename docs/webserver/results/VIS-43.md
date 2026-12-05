# VIS-43: auto style choice picks the worse style

Branch `vis/vis43-autostyle-1205`, code HEAD `10b3d8fb` (base: `vis/render3-1205` 17225c16). Drawing only; no data or biology change.

## Defect
VIS-34 assessments: auto (lowest `layout_score` over styles, band orders, wraps) picked the worse style on urea_cycle
(bands; assessor's best = cell) and artemisinin (spine; best = cell). Urea bands (flow order) alternate mitochondrion
and cytosol bands and draw a 2607 px line; the score saw neither.

## Root cause
`layout_score` has no term for band order, so two drawings with the same crossings tie even when one splits a cell
type's compartments over the page. Flow vs anat order scored 168.2 vs 168.4 on urea; cell paid 143 for width and aspect.

## Change (3 files, new test file)
- `checks/layout_metrics.py`: `band_order_cost(bands)` and `BAND_W = 36`. Units: each time a compartment kind comes back
  after another kind, plus, per cell type, the foreign cell types' bands between its first and last band. Interface
  bands and membrane bands (cell envelope, read outside to inside) are left out; wrapped repeats (tier > 0) are ignored.
- `diagram/__init__.py`: `model_cost(m)` returns (36 x units, units); `candidates` adds it to the score. No extra draws.
- `tests/test_vision_vis43_autostyle.py`: 3 tests (clean 0 / bad > 0, envelope order 0, `_draw` picks cell on a synthetic case).

## Picks (int tip 17225c16 = mine, except urea_cycle); margin = best different style
| pathway | pick | margin |
|---|---|---|
| urea_cycle | bands flow -> **cell** | 34.8 over bands (349.6 vs 384.4) |
| artemisinin | bands flow | 0.5 over cell |
| irinotecan | spine | 0.4 over bands |
| chlorophyll | bands anat, 2 tiers | 71.7 over spine |
| menaquinone | bands flow | 20.0 over cell |
| enterobactin | cell | 0.3 over bands |
| lipid-a | bands anat | 62.9 over cell |
| ceramide-sphingolipid | bands flow | 28.8 over spine |
| coenzyme-a | spine | 32.1 over bands |
| sour-taste | bands flow | 6.4 over spine |
| furochromone | bands flow | 0.1 over spine |
| ent-item6 | cell | 6.9 over bands |

Kit r3-int1 vs r3-v43b (SM-R3): identical 46/48 drawings. urea_cycle auto bands -> cell: crossings 4 -> 2, longest line
2607 -> 1687, empty space 52.5 -> 54.1 %. Explicit bands on urea: order flow -> anat: crossings 4 -> 6, longest 2607 -> 1092.
Queued tests: all `tests/test_vision_*.py` 416 passed, 1 skipped, 0 survivors.

## Review history
1. 0fbcea26 on the old base: three terms (band order, long-line px, main-row end).
2. Rebased (84002dc3): after VIS-39 the end-row term was 1 for bands and 0 for spine and flipped artemisinin to the
   worse spine. Dropped (00e02269).
3. Opus REJECT: B1 membrane bands counted, so lipid-a's correct envelope order paid 36; B2 `long_px` changed no pick and
   narrowed urea's margin (cell paid 25.1). Both fixed in 10b3d8fb.

## Dead ends
- `end_row_cost` (terminal product on the row with most junctions): separated spine from cell on the old artemisinin,
  but noisy elsewhere (1 on most pathways) and wrong once VIS-39 fixed the main row. Removed.
- `long_px` (px beyond 1000 per line): changes no pick. Removed.
- BAND_W 8 flipped sour-taste to spine because interface bands counted; fixed by leaving them out.

## Open questions for the product owner
1. **Is a 6574 px wide cell drawing acceptable as urea_cycle's auto?** (aspect 5.3). It reads best per the assessor
   and has fewer crossings, but needs scrolling. Options: (a) accept; (b) lower `WIDE_COST` (0.04/px over 3000), which
   moves other pathways and needs a re-measure; (c) wrap cell drawings (cell is never wrapped now), costs a layout task.
2. **Follow-up task: group bands by cell type.** The anat order sorts by compartment kind before cell type, so any
   pathway with 2 or more cell types pays at least 72 in bands. Grouping by cell type in `layout_bands` would remove the
   cost at the source and make `BAND_W` unnecessary; touches layout code other workers edit (medium).
3. `BAND_W = 36` is about the smallest weight that flips urea (needs > 30.2). If the follow-up lands, retire the term.
4. Cell types are spelled `hepatocyte` / `hepatocytes` in urea's data and count as different; fixing it is a data
   change outside this task.
5. Irinotecan auto is spine at the int tip (from VIS-38/39, not this task): 3 vs 4 crossings, 0 vs 2 lines through labels.
   Artemisinin, enterobactin and furochromone are within 0.5 of the next style; their picks are near ties.

## Nits (reviewer)
Envelope test labels the periplasm "extra"; wrapped drawings count only first-tier bands.
