# VIS-24 scout map: render.py for fixes R1-R5

Read-only. Worktree C:/t/vr-int, branch vis/render-1203, HEAD d84b1a2b. Line numbers are from that tree.
Defect ids D1-D14 are from RS-0/ASSESSMENT-2026-12-03.md section 5.

## 0. Corrections to the brief

- **assign_rows is a dead stub.** `render.py:819-824` does nothing. `rows_for` (`:827-865`) has no callers.
  The live row assigner is `region_rows` (`:885-942`), called from `layout_bands`, `layout_cell` and `layout_spine`.
  R4 should edit `region_rows`; deleting the two dead functions is free if wanted.
- **Other dead code** (no callers under src/t2pw/vision): `finalize_comps` (`:360`, no-op), `make_pills` (`:751`, no-op),
  `node_region_key` (`:790`), `checks` (`:1688`).
- **Two currency lists.** `vision/currency.py` (35 names, used by render, layout_metrics, extend, bench) and
  `pipeline/cofactor_policy._CURRENCY`, used by `vision/payload.py:25,53` through its own `is_currency`. R3 touches
  only the first. Pipeline is out of bounds for this track.
- **Wrap gate is `diagram/__init__.py:42-44`**, not 37-43 as the assessment says.
- **The sha256 pin is live on this machine.** `test_reaction_transport_fixture_counts_and_pin` only asserts the hash when
  the measuring font path contains "segoeui". C:/Windows/Fonts/segoeui.ttf exists, so the pin runs here. Any change to a
  label, chip, or geometry breaks it; update the constant deliberately.

## 1. Function table

### render.py (1973 lines)

| name | lines | purpose | callers |
|---|---|---|---|
| `_font` | 18-30 | text-width font (env, Segoe UI, bundled DejaVu) | module init |
| `tw` | 37-38 | text width x1.06 | everywhere |
| `wrap` | 41-59 | greedy word wrap, ellipsis after maxlines | Node.measure, lane_text |
| `norm_name` | 68-70 | lowercase, strip punctuation and plural s | build |
| `comp_role` | 73-94 | location name to (role, rank); "intracellular" and "synapse" fall to organelle | build |
| `icls` | 97-105 | interaction type to inh/act/enz/assoc | build |
| `is_directed` | 113-115 | directed interaction types | build |
| `Node` (`measure` 133, `rect` 146) | 118-147 | molecule, junction, pill; label wrap at maxlines=3 | build, many |
| `Edge` | 150-153 | sub/prod/xin/xout/cat/act/inh/assoc | build, assign_layers |
| `build` | 160-357 | IR to model; comps, nodes, edges; reaction merge (232-245); currency copies (253-259); transport sig (308-309); "same as" chips (337-349) | metrics, render |
| `assign_layers` | 366-543 | column (layer) per node; currency stubs (514-525) | layout |
| `Router` (`add_rect` 557, `route` 563) | 550-629 | grid A* over node rects; the only obstacles are nodes and region labels | draw_view |
| `simplify` | 632-643 | drop collinear points | Router.route, draw_view |
| `clip_start` / `clip_end` | 645-667 | clip polyline to node rects | draw_view |
| `path_d` | 668-687 | polyline to SVG path with rounded corners | draw_view |
| `Region` | 688-696 | lane / band / cell / organelle box | layouts |
| `membrane_for` | 697-710 | membrane for a transport: first membrane of B, then A, then any (`(btw or cands)[0]`) | place_transports |
| `place_transports` | 713-748 | home comp or iface band per transport; cell mode iface key | layout |
| `make_pills` | 751-752 | no-op | none |
| `layout` | 755-787 | place_transports, pills, assign_layers, dispatch to spine/bands/cell | render |
| `node_region_key` | 790-791 | returns n.comp | none |
| `compartments_with_content` | 794-799 | comp key to nodes, for used comps | layout_bands, layout_cell |
| `order_key` | 801-803 | outside to inside sort key | layout_bands |
| `scope_columns` | 805-818 | shared columns within a scope | layout_cell |
| `assign_rows` | 819-824 | **no-op stub** | none |
| `rows_for` | 827-865 | **dead** row assigner | none |
| `prep_edges` | 868-882 | predecessor map (cat edges excluded); sets cat_of, catids | all three layouts |
| `region_rows` | 885-942 | **live** row per node: pinned, attached pills, enzymes beside reaction, else mean of predecessor rows; collision walk | layout_bands 1019, layout_cell 1135, layout_spine 1295 |
| `finish_region` | 945-950 | region row span and height | all three layouts |
| `layout_bands` | 953-1055 | lanes from compartments (display_family 1001); band order (flow/anat); bands x tiers; repeats bands per tier (1027-1039); W from widest tier (1021-1024) | layout |
| `place_tiers` | 1058-1085 | split layers into tiers; reverse every second tier (snake) | layout_bands, layout_spine |
| `LEAF_WORDS`, `STOP_WORDS`, `SYNONYM_FAMILY` | 1088-1093 | leaf words; stop words; near-synonym map | display_family |
| `name_tokens` | 1096-1098 | order-free spelling key | layout_bands, build (479) |
| `display_family` | 1101-1108 | band family: SYNONYM_FAMILY, else membrane tokens, else lane | layout_bands only |
| `lane_text` | 1111-1118 | gutter lines: name, "= alias" lines, cell type | layout_bands |
| `layout_cell` | 1121-1252 | cell drawing; does not use SYNONYM_FAMILY; iface label "organelle boundary" (1128) | layout |
| `layout_spine` | 1256-~1316 | single main chain, no compartments | layout |
| `main_chain` | 1317-1356 | longest flow chain | layout_bands, layout_spine |
| `draw_view` | 1357-1536 | route edges (obstacles 1365-1379), clip, draw regions, edges, nodes, legend | render |
| `_bg_at`, `hops_svg` | 1541-1580 | line hops at crossings; background lookup | draw_view |
| `membrane_type` (MTYPES 1581, DOUBLE 1585) | 1588-1594 | er / golgi / mito / nuc / plastid class | draw_view, _bg_at |
| `cross_caption` | 1595-1608 | spine: which two compartments a transport joins | draw_view |
| `node_svg` | 1612-1673 | molecule or junction SVG; "×N" and "same" badges; chip | draw_view |
| `checks` | 1688-1712 | node overlaps, edge-through-node, route fails | none under vision |
| `metrics` | 1714-1757 | counts for auto-pick (chain, compartments, transports) | __init__._draw |
| `pick_style` | 1759-1765 | auto style from counts | __init__._draw |
| `hide_regulation` | 1771-1787 | moves act/inh/assoc/enz to hidden list | render |
| `_sym` | 1801-1830 | legend symbol | legend_svg |
| `legend_plan` | 1832-1888 | legend rows; no "small = ion" row; "copy" row at 1869 | render |
| `legend_svg` | 1890-1926 | legend draw; regulation toggle | render |
| `render` | 1929-1973 | build, hide regulation, layout, legend_plan, draw_view for core and full | __init__._draw, tests |

### diagram package, other files

| file | function | lines | purpose | callers |
|---|---|---|---|---|
| `__init__.py` | `_draw` | 23-45 | tries each style and order; tiers 1 then a snake for aspect over 2.5 (42-44); picks lowest `layout_score` | render_svg, render_html, diagram_metrics |
| `__init__.py` | `render_svg` / `render_html` / `diagram_metrics` / `selfcheck` | 48-79 | public API | generate.py:214, layout_metrics.py:590 |
| `metrics.py` | `crossings`, `model_metrics` | 10-29 | model counts | __init__, layout_metrics |
| `selfcheck.py` | `check_view`, `check_svg` | 47-177 | compares SVG data-* attrs to IR; hard-codes "unplaced (auto state)" (23), "unplaced (no state)" (83, 105, 106, 144) | __init__.selfcheck |
| `currency.py` | `norm`, `is_currency`, `CURRENCY` | 14-19 | name-only lookup | render 15 and 255, layout_metrics 32/261/539, extend, bench, faithfulness |
| `checks/layout_metrics.py` | `_quality` | 452-549 | readability counts on the core view; duplicate_names skips CURRENCY (539) | svg_layout_metrics 387 |
| `checks/layout_metrics.py` | `layout_score` | 551-559 | weighted score; no term for backward arrows, repeated band labels, pile-ups, empty cells, crossband | __init__._draw 39 |
| `checks/layout_metrics.py` | `svg_layout_metrics` / `_core` | 335-391 / 392-409 | calls _quality and layout_score | __init__._draw 38, measure_run, gallery.py 87 |
| `checks/layout_metrics.py` | `measure_run`, `main` | 578-634 | batch measurement | CLI |

## 2. Per fix: functions and current behaviour

### R1 (D1, D2, D3, D13)
- `comp_role` (73-94). "intracellular" and "synapse" fall to the organelle default (94). No synapse or cleft match.
- `SYNONYM_FAMILY` (1091-1093). Used only by `display_family` (1104), which only `layout_bands` calls (1001). `layout_cell`
  (1121-1252) never uses it, so cytoplasm/intracellular aliases get their own organelle or cell box.
- `layout_cell` iface label (1128): "organelle boundary" is hard-coded for any non-cell iface, even for a prokaryote.
- `layout_bands` iface label (959): "boundary (no membrane compartment recorded)".
- `build` line 177 "unplaced (auto state)" and 182 "unplaced (no state)". selfcheck.py 23, 83, 105, 106, 144 must change in the same commit or selfcheck fails.
- `draw_view` 1467: "cell type not stated".
- `membrane_for` (697-710): first membrane of B, then A, then any candidate. No check that the membrane is named for an end.
  Called only from `place_transports` (726). Ties to `test_double_membrane_only_for_real_envelopes` and the iface logic at 728-745.
- D3 "same as" chips: signature at 308-309 is transporter names plus source labels. The compartment pairs (`J.pairs`, set at 293) are not in it.
- Pinned by `test_display_grouping_keeps_names_and_types_membranes` (asserts `display_family("intracellular","organelle") == display_family("cytoplasm","cytosol")`).

### R2 (D9)
- `layout_score` (checks/layout_metrics.py 551-559). Terms: crossings, overlaps, labels, long edges, edge length, bands, duplicate_names, repeated_captions, node_overlaps, aspect shape. Missing: backward arrows, repeated band labels, arrow pile-ups, empty-cell share, crossband.
- `_quality` (452-549) already computes bands, empty_bands, sparse_bands, repeated_captions. Add the new counts here.
- `diagram/__init__.py:39` ranks candidates with `layout_score`. The wrap gate at 42-44 is shared with R5.
- Note: `svg_layout_metrics` is checked against `model_metrics` in `test_svg_metrics_equal_the_model_metrics`. New keys must not change any key that test compares.
- `scripts/extra.py` and `ink.py` are in the assessment's own workspace (not in this worktree); the new definitions are not in the repo.

### R3 (D7)
- `vision/currency.py` (whole file, 19 lines): name-only. Misses "adenosine triphosphate", "s-adenosyl l-methionine", Mg2+, MgCl2.
- `render.py` `build` line 253-257 `cur()`: local copy only if the compound is currency AND not in pw_name AND `uses > 1` AND not transport cargo.
  This is the "only hubs get copies" rule. Side molecules that are used once become main nodes.
- `assign_layers` 514-525 "side substrates" stubs: `side` = single-use source compounds, up to 2 slots if the junction has 0 or 1 enzymes... specifically `slots = {0: 2, 1: 1}.get(len(j.enz), 0)`. Stubs are sized to the reaction, not the main row. Handled in `region_rows` 900-903 and 920-925.
- `legend_plan` 1869-1870 "dashed = local copy" row. Changes to copy behaviour must keep this text true.
- `layout_metrics._quality` 539 excludes CURRENCY from duplicate_names.
- Pinned by `test_transported_currency_keeps_its_link_to_the_reactions_that_use_it` (H+ drawn once with cargo, twice otherwise).

### R4 (D4, D12)
- `region_rows` (885-942) is the live row assigner. It places each node at the mean row of its predecessors, then walks outward to a free row. No crossing reduction, no barycentre pass.
- Ports: there is no port model. Edges go centre to centre on the routing grid (`draw_view` 1362-1364 snaps to CELL=10), then clipped to the rect (1395-1396). "One port per side" is an effect of this, not a data structure.
- Pile-ups on hubs come from many edges ending at the same centre. Fix point: `draw_view` 1381-1397 or `prep_edges`.
- Router obstacles: `draw_view` 1366-1369 adds node rects (pad 4) only. Region labels (1371-1379) are added only in cell and spine mode (`style == "bands"` skips them at 1372). That is D12's root cause: band titles and chips are not obstacles in bands mode. `Router.add_rect` (557) is the place to add them.
- `Router.route` (563-629) uses `allowed` cells near both endpoints (570-573) to get through their own rects.
- `assign_rows` / `rows_for` are dead (see section 0). Do not patch them.

### R5 (D5, D6, D8, D10, D11, D14)
- Band width: `layout_bands` 1021-1024. `W = GUT + 50 + span + 60` where span is the widest tier across all bands (`place_tiers`). All bands get width W.
- `place_tiers` (1058-1085): cuts layers into `tiers` runs; every odd tier is mirrored (1079-1081) = the snake (D5 backward arrows).
- Repeated bands per tier: `layout_bands` 1027-1039 (`for t in range(tiers)`, each band rebuilt in tier t if it has nodes there). Repeat of "plastid" and "unplaced" comes from here.
- Wrap gate: `__init__._draw` 42-44. Triggered only for the tier-1 candidate and not for "cell". No wrap connector is drawn with a route; the connector is implicit in the snake.
- `wrap()` (41-59) and `Node.measure` (139-140): maxlines=3 default. D10 truncations. Complex nodes use the same limit.
- D6 density: no per-band column packing; `place_tiers` is global.
- D8 (restated steps): merge is exact-copy only, in `build` 232-245 (signature = same substrate and product sets, compartment, and direction). Variant steps are not merged. Biology decision (D8 is PO).
- D11 legend: `legend_plan` 1832-1888 has no "small white = ion or cofactor" row. `lane_text` (1111-1118) puts every alias as "= name" with `wrap(…, maxw, 3)` for a gutter of GUT-36; overflow at 7 px per alias line.
- D14 no-op transport: `place_transports` (713-748) with ca==cb gives membrane_for a home. In `build` (299-306) `inst()` returns the same node for source and destination when they share a compartment, so xin and xout both touch one molecule. `draw_view` 1384-1388 special-cases only an edge whose two ends are the same node, not the junction, so the transport is routed as two edges to one node. Fix target: `build` 299-306 or `draw_view` 1384.
- Exact-duplicate reaction merge ×2: `build` 232-245 sets `merge_note`; `node_svg` 1619-1624 writes the tooltip; `legend_plan` 1865-1866; selfcheck.py 96 requires the badge text.

## 3. Conflict matrix

Overlap = functions or lines both fixes must edit.

| pair | overlap | level | what collides |
|---|---|---|---|
| R1 x R3 | `build` (253-259 for R3, 308-309 for R1, 177/182 for R1 names) | low | different lines of `build`; both change `build` |
| R1 x R5 | `layout_bands` (959 label for R1, 1021-1055 for R5), `lane_text` / display_family | medium | both edit the lane and label section |
| R1 x R2 | none in render; `_quality` duplicate_names uses name only | low | |
| R1 x selfcheck (all) | selfcheck.py 23, 83, 105, 106, 144 must follow R1 names | high coupling, no conflict if one commit | |
| R2 x R5 | `__init__._draw` 42-44 (wrap gate) | medium | R5 may change when wraps are tried; R2 changes the score that picks among them |
| R2 x R3 | `_quality` line 539 CURRENCY | low | |
| R3 x R4 | `assign_layers` stubs (514-525), `region_rows` stub branch (920-925) | medium | R3 changes which molecules become stubs; R4 changes how region_rows places them |
| R3 x R5 | `legend_plan` 1869-1870 (copy row); `build` cargo | low | |
| R4 x R5 | `layout_bands` (calls region_rows 1019; band loop 1027-1050), `draw_view` 1365-1379 (obstacles; R5 may add band titles as obstacles) | high | both need `draw_view` and `layout_bands` |
| R4 x R1 | none | low | |
| R5 x legend (D11) | `legend_plan` 1832-1888 | low alone; medium if R3 also adds a row | |

Recommended merge order (fewest conflicts first):
1. **R1** (labels, names, membrane_for, comp_role, selfcheck names). Changes text, so the sha pin is updated once here.
2. **R3** (currency and copies; build and assign_layers). Builds on R1's build changes.
3. **R4** (region_rows and router obstacles). Needs R3's stub behaviour settled.
4. **R5** (place_tiers, band loop, wrap gate, legend, lane_text, merge tooltip). Last of the layout changes, because it touches layout_bands and draw_view together with R4.
5. **R2** (score and candidate weights). Last, so it is tuned against the final drawings. Its only shared code is the wrap gate, which R5 has already changed.

## 4. Tests that pin behaviour

tests/test_vision_diagram.py
- `test_svg_valid_complete_and_checked[*]` (every fixture): selfcheck must pass. Sensitive to R1 names, R3 copies, R5 repeats and badges.
- `test_deterministic_and_metrics[*]`: style must be one of three. Loose; R2 and R5 can change the pick safely.
- `test_reaction_transport_fixture_counts_and_pin`: exact jn counts plus **sha256 pin, active on this machine** (segoeui present). Every R1, R3, R4, R5 change to output text or geometry breaks it. Update the constant in the same commit as the change, with the reason.
- `test_every_style_order_and_wrap_draws_everything[*]`: all styles x tiers 1-3 x orders must pass selfcheck. Sensitive to R4 and R5 most.
- `test_display_grouping_keeps_names_and_types_membranes`: pins display_family equality and membrane_type. R1 touches SYNONYM_FAMILY and display_family.
- `test_line_bridges_only_where_lines_cross[*]`: hops <= crossings, node_overlaps == 0. R4 router changes.
- `test_double_membrane_only_for_real_envelopes[*]`: membrane_type and double-line. R1 membrane_for may change.
- `test_transported_currency_keeps_its_link_to_the_reactions_that_use_it`: H+ drawn 1 time with cargo, 2 times alone. R3 must keep this.
- `test_chained_transports_in_one_membrane_keep_flow_order`: T2 layer < T10 layer. R1 and R4 must keep it.
- `test_bad_font_env_falls_through`, `test_html_is_self_contained`: unaffected.

tests/test_vision_layout.py
- `test_svg_metrics_equal_the_model_metrics[*]` (3 fixtures): equality of SVG and model metrics on a fixed key list. R2 must not add to that list or change those values.
- `test_svg_readability_counts_hand_made`: exact long_edges, edge_length, non_straight, and score ordering. R2 changes score; the exact counts stay unless `_quality` changes.
- `test_compartment_box_overlap_unlabeled_and_duplicate`: exact counts (3, 1, 1, 1). Hand-made SVG; R1 label text does not reach it.
- `test_svg_aspect_ratio_and_totals`, `test_svg_hand_made`, label tests: hand-made or label_lines only. Unaffected by render changes.
- `test_gallery_assemble_writes_page_and_small_png`: uses svg_layout_metrics; keys must stay.

Run time: **unknown**. No timing for either file is recorded in docs/ (grepped docs/vision). docs/vision/results/V7b.json cites a log under C:/t/vis-runs/logs/ that I did not open.
