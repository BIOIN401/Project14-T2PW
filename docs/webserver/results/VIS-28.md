# VIS-28 (R4): crossings, ports, obstacles (D4, D12)

Branch `vis/r4-cross` from d84b1a2b. Code commit cbfa0849. Only `src/t2pw/vision/diagram/render.py` and the sha pin in
`tests/test_vision_diagram.py` changed.

## What changed
1. `refine_rows` (after `region_rows` in `layout_bands`, `layout_cell`, `layout_spine`): barycentre ordering plus adjacent
   swaps per (region, layer), 4 forward/backward sweeps. Only units of identical shape swap (a node with its own
   enzyme/stub/pill rows in the same layer), so occupied rows, pinned rows and enzyme-beside-reaction placement hold. A
   change is kept only if straight-line crossings of the touched lines drop (or stay and get shorter). Deterministic.
   Dead `assign_rows` / `rows_for` untouched.
2. Router: crossing an existing perpendicular line costs `XCOST=12` (a detour is cheaper). This did most of the work:
   the straight-line proxy showed only 13 crossings in coenzyme-a where 19 were drawn, so the rest came from channel
   choice in the router, not from row order.
3. Ports: `route_edges` runs twice. Pass 1 routes centre to centre; `plan_ports` reads the side each line arrived at;
   pass 2 gives every line on a hub side (2+ lines) its own port, 20 px apart (10 px when the side is short), ordered by
   where the line comes from, entering through a one-cell stub. No ports on the pointed sides of complex/nucleic nodes
   or on sides too short to fit them. A port route that fails retries centre to centre.
4. Text obstacles in every style (`text_boxes`): step captions ("same as", "merged", cross captions) under junctions,
   band/lane titles, region and interface labels, cell titles, spine captions.
   The kit's "edges through labels" in the base was almost all a line leaving a junction through its own caption badge.

## Numbers (auto style, kit label vis28-1 vs base1203)
TOTALS crossings 70 -> 32, backward 24/118 (same), overlaps 1/36 (same), selfcheck 36/36, empty 50.8 -> 48.5,
jargon 14 -> 12, truncated 6, currency_main 2. Pile-ups 5 -> 0 (ceramide 3 -> 0), edges through labels 15 -> 0.

| pathway | crossings | pile-ups | through text |
|---|---|---|---|
| menaquinone | 1 -> 1 | 0 | 2 -> 0 |
| enterobactin | 7 -> 5 | 1 -> 0 | 1 -> 0 |
| lipid-a | 17 -> 9 | 1 -> 0 | 4 -> 0 |
| ceramide-sphingolipid | 7 -> 2 | 3 -> 0 | 1 -> 0 |
| chlorophyll | 6 -> 2 | 0 | 1 -> 0 |
| coenzyme-a | 19 -> 6 | 0 | 0 |
| sour-taste | 0 -> 0 | 0 | 5 -> 0 |
| furochromone | 7 -> 6 | 0 | 0 |
| ent-item6 | 6 -> 1 | 0 | 1 -> 0 |

Full table: `docs/webserver/evidence/VIS-28/table.md`. Lines through text counted with the kit's `edges_through_labels`
(layout_metrics `_quality`: edge-vs-text pairs, texts of the edge's end nodes excluded, band/lane texts excluded by that
metric; band titles are still obstacles here).

## Pin and tests
sha256 pin in `test_reaction_transport_fixture_counts_and_pin` changed e6d9bc34... -> b7b284ef3025...81a0d3 because rows and
routes changed. test_vision_diagram + test_vision_layout: 40 passed, BW_EXIT 0 (log C:/t/vis-runs/logs/vis28-t2.log).
Ran through `bounded_run.py` directly: the guard hook rejects the queue.sh form (command text lacks bounded_run.py).

## Eye check
Looked at coenzyme-a, lipid-a, ceramide, sour-taste auto PNGs: cleaner, no arrowhead stacks, no line through captions.
Remaining ugliness: lipid-a and sour-taste still have very long vertical lines across bands (layout/wrap, R5); coenzyme-a
still has a few long loops around the wrap. Auto style choice changed for sour-taste (bands -> cell) and furochromone
(bands -> cell) because the score moved; ceramide backward arrows 3 -> 9 and furochromone 6 -> 0 come from the same
re-pick, total unchanged.

## Dead ends / notes
- First `refine_rows` did nothing (a bug: a head with satellites excluded itself). Fixed; even then row order alone took
  coenzyme-a only 19 -> 11; the crossing cost took it to 6.
- Untested: interplay with R1/R3/R5 branches; expect conflicts in `draw_view` and `layout_bands` call sites only.

## Open questions for the PO
1. Crossing cost XCOST=12 lengthens some lines (edge_length +259 px on lipid-a, sour-taste +1043 px). Keep, or lower
   to 6 for shorter lines and ~2-4 more crossings? Cost of lowering: a re-measure.
2. Straight-line crossing proxy ignores wrap tiers; a tier-aware version belongs with R5. Fold it in there?
