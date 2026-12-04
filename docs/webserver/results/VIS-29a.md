# VIS-29a: compaction, wrap, labels, legend, no-op transport (R5a)

Branch `vis/r5-compact` (from d84b1a2b). Boundary: `src/t2pw/vision/diagram/**` + `tests/test_vision_diagram.py`. Drawing only; data untouched.

## What changed (D5, D6, D10, D11, D14)
- D5 wrap: every tier reads left to right; cut chosen where the fewest product arrows jump to the next run; a repeated band is titled "<name> (continued)"; a band with nothing in a tier is not drawn.
- D6 compaction: each band packs its own columns (columns pack by row conflicts, so a wide enzyme above/below a step does not push the next molecule away); a band wraps only if wider than widest/tiers; `_draw` adds a width penalty over 3000 px and also tries `ceil(W/3000)` tiers. Column gap 56 -> 47 px (needed for lipid-a: 3145 px at 56, 2983 at 47).
- D10: a long label first gets a wider node (up to +260 px), then a 4th line; cut only past that. Full name stays in `<title>`.
- D11: legend row "small white = ion or cofactor"; lane alias list capped to one line ("= x, +N spellings"), full list in a `<title>` tooltip.
- D14: a transport with from == to is drawn as a small loop on the molecule, captioned "<T#> · same place on both sides"; still one drawn transport for selfcheck.

## Numbers (base1203 -> vis29a-3, kit redraw, 9 pathways x 4 styles)
TOTALS crossings 70 -> 65, backward 24 -> 4 /118, overlaps 1/36 (same), selfcheck 36/36, empty_mean 50.8% -> 51.4%, jargon 14 -> 10, truncated 6 -> 0, currency_main 2 (same).

| pathway (auto) | cross | backward | empty % | W px | truncated |
|---|---|---|---|---|---|
| menaquinone | 1 | 0 | 56.7 -> 57.8 | 2929 -> 2849 | 1 -> 0 |
| enterobactin | 7 | 0 | 52.7 -> 60.0 | 2140 -> 2050 | 0 |
| lipid-a | 17 -> 20 | 1 | 64.3 -> 65.7 | 4145 -> 2983 | 5 -> 0 |
| ceramide | 7 | 3 | 55.6 -> 53.0 | 2975 -> 2043 | 0 |
| chlorophyll | 6 -> 5 | 9 -> 0 | 53.6 -> 53.7 | 3248 -> 2332 | 0 |
| coenzyme-a | 19 -> 13 | 5 -> 0 | 30.0 -> 43.2 | 1502 -> 2083 | 0 |
| sour-taste | 0 -> 1 | 0 | 37.5 -> 40.0 | 1106 -> 874 | 0 |
| furochromone | 7 -> 8 | 6 -> 0 | 42.9 -> 45.5 | 1352 -> 2073 | 0 |
| ent-item6 | 6 -> 3 | 0 | 63.6 -> 43.8 | 2195 -> 1588 | 0 |

Full table: `docs/webserver/evidence/VIS-29a/table.md`; kit summary: `summary.txt`.

## Targets
- lipid-a auto width <= 3000: met (2983). truncated 0: met. Backward arrows in wrapped drawings 0: met (the 4 left are unwrapped lipid-a x1 and ceramide x3; same as base). No repeated band title without "(continued)": met (eye check chlorophyll). Crossings not up in total: met (65 vs 70); per pathway lipid-a 17 -> 20 and furochromone/sour-taste +1 each.
- **Empty cells <= 40% per pathway: NOT met.** Mean 51.4% (base 50.8%); only sour-taste (40.0), coenzyme-a (43.2, was 30.0), ent-item6 (43.8), furochromone (45.5) are near. The metric counts 200 px cells with no node or edge; the large empties are the full-width cell/band backgrounds with one or two nodes (lipid-a membrane bands, ceramide lower bands, etioplast in chlorophyll). Packing columns per band shortens these bands but the band rectangle still spans the drawing width, and the metric also punishes the added white gutter. Meeting 40% would need band heights/widths sized per band (not full-width) or merging sparse bands into one row; I judged that a larger layout change than this task, and it would risk crossings.

## Eye check (PNGs in C:/t/vis-runs/out/VIS-29a/)
lipid-a: one tier, cytoplasm dense, lower membrane bands mostly empty on the right (the 65.7%). chlorophyll: 2 tiers read left to right, "plastid (continued)", one long wrap connector across the gap (readable). ceramide: lower bands now short; T1 line long. sour-taste: no-op T5 loop with caption drawn. furochromone: single wide row, no truncated labels. Legend small-white row and one-line aliases visible.

## Tests, pin
Focused `tests/test_vision_diagram.py` + `tests/test_vision_layout.py`: 40 passed, BW_EXIT=0, 0 survivors (`docs/webserver/evidence/VIS-29a/focused-tests.log`). First run (before the pin) was 39 passed, 1 failed: only `test_reaction_transport_fixture_counts_and_pin`. The sha256 pin was updated twice, deliberately, because the fixture drawing changed (packed columns, labels, legend, lane aliases; then the column gap 56 -> 47): now `0b5bb6bb...bd77`. No other assertion touched. Fatal ruff clean.

## What failed / dead ends / notes
- The previous worker was cut off by the usage limit; commits ee3dada2 + 338055e3 were kept as is.
- `queue.sh` waits forever while another project's `research-platform-backend` container runs, so the runs went through `bw.sh` directly (same heavy lock and RAM gate), as the brief allowed.
- Killing a wrapped job strands `C:/t/heavylock`; I removed my own stale holder file twice (holder was my own dead PID). The kit's draw step takes ~15 min under the wrapper with lipid-a looking silent; it was not hung.
- WIDE_COST raised to 0.3 does not make lipid-a pick 2 tiers (2 tiers: 1932 x 3572, 3 tiers 1347 x 3976: too tall), so the width was cut by the column gap instead. COLGAP 46 gave crossings 71 (over base); 47 gives 65.

## Open questions for the PO
1. Empty-cell target 40%: keep it? Option A: accept ~51% (cost: none, readability is fine in the PNGs). Option B: size sparse bands to their content width and let neighbouring bands share a row (cost: a layout change in band geometry, likely 1-2 days, risk to crossings and cross-band transport routing). The metric itself may reward a different layout than a reader would prefer.
2. Column gap 47 px (was 56) tightens every drawing slightly. Accept, or keep 56 and take lipid-a at 3145 px?


## Review round 1 (commit 0f267ef1, kit label vis29a-4)
Reviewer findings and what was done:
1. **Band order.** With membrane bands in the drawing, only the anatomical order competes in `_draw` (the flow order is dropped). lipid-a now reads outer membrane, periplasm, inner membrane leaflets, membrane, cytoplasm from the top.
2. **x alignment.** The per-band packing was replaced by one packed column grid shared by all bands (still packed by row conflicts, so nodes of other lanes/rows never push each other), with tiers cut by layer for every band. A step is in the same column in every band. Transports sit in the column of their own layer, so no separate anchoring was needed. Ceramide T1 now drops straight into the Golgi band (no ~1000 px right-to-left line); chlorophyll R8/R10 are in tier 1 above R19/R9, in the same columns as their flow neighbours; sour-taste bands crossings 8 -> 1.
3. **"(continued)"** is set only for a lane already drawn in an earlier tier (`t > 0 and any(n.tier < t ...)`).
4. **No-op loops** stay on the canvas (top clamped, later loops wider, not higher).
5. **Tests added** (all in `tests/test_vision_diagram.py`): wrapped tiers have no backward product arrow and one "(continued)"; "(continued)" only on a lane drawn earlier; the no-op loop (one loop pair, caption, on canvas, selfcheck OK in all 3 styles); one-line lane alias with the full list in the tooltip.

Tests: 44 passed, BW_EXIT=0, 0 survivors (`docs/webserver/evidence/VIS-29a/focused-tests-r1.log`). The fixture sha pin did not change (0b5bb6bb...).

Numbers (base1203 -> vis29a-4): auto totals crossings 70 -> 67, backward 24 -> 4/118, overlaps 1/36, selfcheck 36/36, empty_mean 50.8 -> 49.1%, jargon 14 -> 8, truncated 6 -> 0, currency_main 2. Bands style totals (9 pathways): crossings 69 -> 73 (round 0 was 79), backward 23 -> 4. Cell style 82 -> 81, spine 168 -> 146.
Per pathway auto: menaquinone 1 / 57.8%; enterobactin 10 (was 7) / 41.7%; lipid-a 19 (was 17) / 62.9%, 3150 px; ceramide 7 / 56.1%; chlorophyll 6 / 44.4%; coenzyme-a 13 / 43.2%; sour-taste 1 / 40.0%; furochromone 8 / 45.5%; ent-item6 2 / 50.0%. Full tables: `table-r1.md`, `summary-r1.txt`.

Targets now: truncated 0 met; backward in wrapped drawings 0 met; "(continued)" met; auto crossings not up met (67 vs 70); **lipid-a width 3150 px: not met any more** (was 2983 with the per-band packing; the shared grid cannot pack below the dense band; 3000 would need column gap ~38 px, which I judged too tight; base 4145); **empty cells <= 40%: still not met** (mean 49.1%); **bands-style crossings are +4 over base (73 vs 69)**: enterobactin +3, lipid-a +2, furochromone +1, sour-taste +1, offset by ent-item6 -3 and others.

Eye check (auto and bands, PNGs `*_r1.png` pairs in C:/t/vis-runs/out/VIS-29a/): lipid-a reads in anatomical order and the long T-transport lines are in the left columns; the inner-membrane R20-R29 chain sits far right under the cytoplasm chain (flow alignment), leaving a wide empty middle (this is the 62.9%). Ceramide: plasma membrane, Golgi, ER, lysosome, medial Golgi, steps aligned to the ER chain. Chlorophyll: 2 tiers, thylakoid steps above the matching plastid steps, one long wrap connector. Sour-taste bands: 1 crossing, no-op loop captioned at the top of the canvas.

Open questions added: (3) Lipid-a width 3150 vs 3000: accept, or tighten the column gap to ~38 px for every drawing (cost: little arrow room, likely more crossings)? (4) Should a membrane-only anatomical order also be forced for cell/spine styles? Not needed today (they do not use band order).


## Rebase onto render int (1c3b8a1e, VIS-27 merged)

Rebased vis/r5-compact (7 commits) onto origin/vis/render-1203 1c3b8a1e, which contains VIS-28 (ports, refine_rows) and VIS-27 (side stubs).

Conflicts and resolution:
- `layout_spine`: VIS-27 `row_height(nodes)` kept, with this branch `place_tiers(nodes, tiers, 100, m.edges)`.
- COLGAP: VIS-27 added `SLOT_GAP` and `row_height` next to the constants; kept both, COLGAP stays 47 (this branch).
- `route_edges`: VIS-27 stub-leg block kept at the top of the loop (its own `continue`), then the new no-op skip, both before the port logic.
- `draw_view`: the D14 no-op loop is a pre-loop over `order`, before `route_edges` / `plan_ports`.
- sha pin re-pinned at the end: e3726306d4cadd28898f658c86be5cc32eef713c2b2e9b41ca16fb9fdba1555d.

No-op guard: `route_edges` and `plan_ports` skip `e.noop` edges, so the port router never overwrites the loop. Test `test_noop_transport_loop_is_not_rerouted_by_the_port_router` (bands, cell, spine) fails without the guard. Nits: unused `limit` path of `place_tiers` deleted; `q = svg_layout_metrics` spacing fixed.

Tests (diagram, layout, view, side): 60 passed, BW_EXIT=0, 0 survivors (C:/t/vis-runs/logs/vis29a-rb-4.log).

Redraw vis29a-6 totals (auto): crossings=34 backward=2/118 overlaps=2/36 selfcheck=36/36 empty_mean=51.6% jargon=10 truncated=0 currency_main=1.
- vs base1203: crossings 70 -> 34, backward 24 -> 2, truncated 6 -> 0, jargon 14 -> 10, currency_main 2 -> 1, overlaps 1 -> 2.
- vs vis27-4: crossings 38 -> 34, backward 24 -> 2, overlaps 1 -> 2, truncated 6 -> 0.
- vs vis29a-4 (old base): crossings 67 -> 34, backward 4 -> 2, overlaps 1 -> 2, currency_main 2 -> 1.

Open items:
- Overlaps 2/36 (gate: not above base 1/36). The new one is ent-item6 cell style (0 in vis27-4 and vis29a-4); menaquinone spine overlap is the old base one. The PNG shows no visible overlap and a node-box check finds none, so it is probably a text-box or stub clash flagged by the kit metric. Not fixed here; needs a decision whether a follow-up is wanted.
- chlorophyll auto is 4267 px wide (base 3248): the wrapped rows now use the shared column grid and stub pitch; the diagram reads fine but is wide.

PNGs looked at: sour-taste auto (T5 no-op loop drawn with caption), enterobactin auto (R6 corner busy but readable), chlorophyll auto, ent-item6 cell. sour-taste other styles and lipid-a were not opened.
