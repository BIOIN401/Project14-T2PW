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


---

# Phase 2: rebased onto the integration tip, re-tuned, judged per pathway

Rebased `vis/r2-auto` onto `origin/vis/render-1203` (4d8a7e33: VIS-28 crossings, VIS-27 side molecules, VIS-29a compaction, VIS-25 labels).
Code commits: `de2adfd1` (three render nits, below), `ee62dc35` (weight), phase 1 code `e40edb6b` (rebased). Phase 1 sha pin: unchanged
(the pin fixture has no no-op transport and the choice code does not change its drawing).

## Rebase conflict
One conflict, `src/t2pw/vision/diagram/__init__.py`, the ranking loop. VIS-29a added `WIDE_COST` to the score and a second wrap trigger
(`W > WIDE`, third tier count `ceil(W/WIDE)`); phase 1 turned the loop into the `candidates()` generator. Resolved by keeping VIS-29a exactly
as it was inside `candidates()`: the yielded score is `layout_score(q) + WIDE_COST * max(0, W - WIDE)`, and the wrap trigger and tier set are VIS-29a's.
Phase 1 extra score terms stay in `layout_score` / `SCORE_W`. The unwrapped drawing of every style is still always offered.

## What changed in phase 2
- `SCORE_W["repeated_captions"]` 1 -> 5 (one number, in the one table). After the VIS-25/27/28/29a drawings, the spine style still won ceramide
  (81.3 vs bands 82.0) and sour-taste (38.4 vs bands 47.9) by a few points although it only names the compartment as small captions under 6 and 4 nodes.
  With weight 5 the pick is the same for every weight from 4 to 6 (checked offline over all 117 candidates per pathway with `p2-tune.py`), so it is not on a knife edge.
- No other weight moved. Targets held: crossings 32 (cap 34), backward 4 (cap 4), overlaps 1/36, selfcheck 36/36.

## Eye picks, reason, auto pick (all 4 PNGs of all 9 looked at, vis26-rb = rebased tree with phase 1 weights; vis26-2 = final)
| pathway | eye pick | why it is easiest to follow | auto before (vis26-rb) | auto now (vis26-2) | match |
|---|---|---|---|---|---|
| menaquinone | bands | the chain runs left to right in the intracellular row, cytoplasm above and extracellular below, one transport line drops out; cell has the same chain but the T2 line cuts across it; spine tangles the catalysts | bands, 1 cross | bands, 1 cross | yes |
| enterobactin | cell | envelope shown as a box, import on the left and export on the right, 4 crossings; bands has a product arrow pointing back up to the left (ferric complex); spine is a knot at R4/R6 | cell, 4 | cell, 4 | yes |
| lipid-a | bands | the only style where each of the many membrane leaflets is a labelled row; cell repeats ten empty membrane rows, spine is a 27-crossing tangle. Still tall and sparse (63 % empty) | bands, 12 | bands, 12 | yes |
| ceramide | bands | five stacked compartments (ER, ER to Golgi, Golgi, lysosome, medial Golgi): every step visibly sits in its compartment and the one transport (T1) is a single drop. Spine hides the compartment in captions and sends T1 around the whole figure; cell is 4.8:1 | spine (wrapped 2 tiers), 2 cross, 1 back | bands, 2 cross, 3 back | yes (was no) |
| chlorophyll | bands unwrapped | plastid, etioplast and thylakoid rows, one reading direction, 1 crossing; 4267 px wide (R5 wrap is the proper fix for width). Spine is as wide and shows the compartment only as captions | bands, 1 | bands, 1 | yes |
| coenzyme-a | spine | after VIS-25 the main chain is one straight row with 3 crossings and the few outside items captioned; bands needs 10 crossings and a tangle in the cytoplasm row, cell the same | spine, 3 | spine, 3 | yes |
| sour-taste | bands | seven compartments as rows; each transport is a vertical line from its source row to its target row and the caption names from and to. Spine is a stack of unrelated rows, cell crosses its own boxes | spine, 2 cross | bands, 2 cross | yes (was no) |
| furochromone | bands | one compartment, one labelled row, main chain straight; cell repeats the title "cell" twice inside the box; spine is the same picture without a place label | bands, 5 | bands, 5 | yes |
| ent-item6 | cell | same layout as enterobactin, fewer long lines than bands | cell, 2 | cell, 2 | yes |

Auto matches the eye on **9 of 9** (7 of 9 before the weight change). Per-pathway candidate scores (all styles, orders and 1..4 tiers, final weights) are
recomputed by `docs/webserver/evidence/VIS-26/p2-tune.py` from `p2-enum.json` (produced by `p2-enum.py`). The two pathways that moved:

| pathway | candidate | before (rcap 1) | after (rcap 5) |
|---|---|---|---|
| ceramide | spine/flow/2 (6 captions) | 81.27 | 105.27 |
| ceramide | bands/flow/1 | 81.97 | 81.97 |
| sour-taste | spine/flow/1 (4 captions) | 38.43 | 54.43 |
| sour-taste | bands/flow/1 | 47.90 | 47.90 |
Correction of the phase 1 wording: lipid-a and chlorophyll are not "bands only" by rule. `candidates()` offers cell, spine and the anatomical band order for them too; bands still wins on score. The tune script also lists wrapped counts (3 or 4 tiers) that the real tree never generates for chlorophyll (its tier set from aspect and width is only 2 tiers), which is why the offline table can show a 3-tier chlorophyll while the redraw shows the unwrapped one.
For chlorophyll, bands against spine is a toss-up by eye (both are 4265 px wide; bands shows the rows, spine is more compact); I kept bands, which is what the gate offers anyway.

## Totals, vis25-4 (integration tip) -> vis26-2, auto style (`p2-table-vs-vis25-4.md`; vs base1203 in `p2-table-vs-base1203.md`)
| metric | base1203 | vis25-4 | vis26-2 |
|---|---|---|---|
| crossings | 70 | 32 | 32 |
| backward product arrows | 24/118 | 4/118 | 4/118 |
| node overlaps | 1/36 | 1/36 | 1/36 |
| selfcheck | 36/36 | 36/36 | 36/36 |
| empty-cell share (mean) | 50.8 % | 55.2 % | 57.1 % |
| jargon / truncated | 14 / 6 | 0 / 0 | 0 / 0 |
| currency on main row | 2 | 1 | 1 |

Backward arrows stay at 4 (ceramide 3, lipid-a 1), not 0. Ceramide R10/R14 return sphingomyelin breakdown to ceramide in the ER: that cycle is in the data, and the only
0-backward ceramide drawings are 3 to 4 tier wraps with 15 to 24 crossings (far above the cap of 34 in total). So the cycle is drawn back inside the ER band, as a cycle.
The ceramide pick costs two more backward arrows than the spine did (1 -> 3) and the empty share rose 1.9 points; both are the price of showing every compartment as a row.

## The three render nits (code commit `de2adfd1`)
a. `draw_view` now computes the D14 no-op loop points and caption box first and appends them (loop segments padded 3 px, caption box) to `rects` before `route_edges`, so other lines route around them. Test: `test_noop_loop_and_caption_are_router_obstacles`.
b. The no-op caption pill is moved up or down (offsets 0, -18, -36, +18, +36, -54 px) to the first spot that overlaps no node box or text. In sour-taste cell the T5 chip is now readable (looked at the PNG). Same function, same test.
c. Cell view `grp()` counts named cell types over every compartment, exactly like `eff_group`. Test: `test_cell_view_counts_cell_types_like_eff_group` (an untyped nucleus no longer joins "Type A" when an outside place names "Type B").
Side effect to know: routing around the loop adds one crossing to sour-taste spine (2 -> 3) and two to sour-taste cell (3 -> 5); neither is the auto pick, so auto totals are unchanged.

## Tests
Focused `tests/test_vision_diagram.py tests/test_vision_layout.py tests/test_vision_labels.py tests/test_vision_view.py tests/test_vision_side.py` on the clean committed tree (HEAD `ee62dc35`):
**75 passed, BW_EXIT=0**, log `C:/t/vis-runs/logs/vis26-p2-a3.log` (earlier runs a1, a2 identical). Fatal ruff clean on every changed file.

## What failed / dead ends
- My first attempt to edit the tree while the baseline redraw (vis26-rb) was still queued would have mixed code; I stashed the edits until it finished.
- Raising crossings or backward weights did not help ceramide and sour-taste (spine and bands move together); only the caption term separates them.
- Offline tuning enumerates 1..4 tiers for every style, but the real tree only generates the tiers its aspect/width rule gives, so for chlorophyll the offline best (3 tiers) is not a real candidate; the real pick is unwrapped bands, as the kit redraw confirms. It does not change any pick.

## Open questions for the PO
1. **Ceramide: show the cycle with 3 backward arrows (bands) or the 1-backward spine?** My eye says bands (every compartment is a visible row). Option A: keep bands (now). Option B: raise `backward_products` to about 18 (with `repeated_captions` 5; checked offline), which flips ceramide back to the spine (costs: spine hides the compartments and sends T1 around the figure). Cost of A: two more arrows pointing left on one pathway.
2. **Chlorophyll is 4267 px wide.** Unchanged since phase 1; R5 wrap with a visible connector is the real fix, not another weight.

## Review round 1 (Opus REJECT, blocker B1) and the fix, commit `8178d117`
Blocker: the no-op caption search kept its natural spot when none of the six vertical offsets was free, so on sour-taste BANDS (the auto pick) the T5 junction was drawn over its own caption.
Fix: the search also tries two horizontal spots (plus or minus half the caption width plus 24 px), never takes a spot that touches the transport junction it names, and when no spot is free takes the one with the least overlap.
Test `test_noop_caption_never_sits_on_its_own_transport_junction` uses the real sour-taste IR (`tests/data/vision/nit/ir_sour_taste.json`, 22 KB, its own folder so the fixture globs of the other tests do not pick it up). It fails on the previous commit (bands) and passes now.
Looked at sour-taste auto/bands/cell/spine (vis26-3): in bands the chip now sits left of T5 on its row and is readable; spine chip is clear of the junction. In cell the chip is still about 145 px above T5 (near T6, because the loop is drawn on the molecule and T5 is the transport below it); moving it next to T5 would need the loop itself moved, not done (open point for the reviewer).
Numbers vis26-2 -> vis26-3 (auto): crossings 32 -> 30 (sour-taste bands 2 -> 0), backward 4/118, overlaps 1/36, selfcheck 36/36, empty 57.1 %, jargon 0, truncated 0, unchanged otherwise; auto still matches the eye on 9 of 9. Compare: `p2-table-vs-vis26-2.md`.
Focused tests on the clean committed tree: 76 passed, BW_EXIT=0 (log `C:/t/vis-runs/logs/vis26-p2-b2.log`).
