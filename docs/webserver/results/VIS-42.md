# VIS-42: transport pills far from their loops; catalysis detours

Status: DEFERRED (not merged). Branch `vis/vis42-detours-1205` (base `b60a487b`), code commits `77779f5b` (rejected) and `447029b4` (rework).
Decided by SM-R3, 2026-12-05.

## Defects (VIS-34 irinotecan assessment)
- N2, all styles: a transport drawn only as a self-loop on its molecule keeps its T# pill in a free grid cell up to ~390 px away
  (bands T4 at y=65, loop at y=423).
- N3, bands + cell: UGT1A1 above R2 is wired by a ~900 px detour (bands path 715,356 -> 1085 -> 495 -> R2) although a ~100 px straight drop is free.

## Root causes found
- N2: the loop is drawn on the molecule by `draw_view`, so the transport junction has no routed edges; layout leaves it (and its
  transporter pills) wherever a cell was free.
- N3: loop captions ("T# · same place on both sides", 148x16 px) are placed before routing. One sat across the straight enzyme-to-step drop
  and, being a router obstacle, forced the catalysis line round the row.

## What was tried
1. `77779f5b`: pill group moved to the nearest free spot by the loop apex; loop captions penalised for overlapping a catalysis drop;
   a 4-variant wrapper (rules on/off) keeping the variant with the fewest crossings. Opus review: REJECT. Reasons: the caption penalty was an
   area term that never fixed the real case (the blocker is a free-standing caption, not an overlap with other rects); the 4-variant wrapper
   raised render time (irinotecan bands 0.92 s to 4.28 s); no region guard on the pill move; tests passed on base (import-only).
2. `447029b4` rework: caption spot search skips a spot across a straight drop (free off-drop spot, then free on-drop, then least overlap);
   pill pin only when more than 120 px away and the junction's compartment equals the molecule's; a changed drawing is routed with and
   without the rules and the first variant not worse on route_fail, crossings and edges-through-captions wins.
   Result, r3kit compare v42-b12 vs v42-r5, 12 pathways x 4 styles: 47/48 identical, WORSE empty. Only irinotecan cell changes:
   crossings 5 -> 4, longest edge 990 -> 554 px.
3. Numbers behind the rejections (irinotecan, same kit): caption rule alone in bands: crossings 4 -> 2, longest 910 -> 472, but
   edges_through_labels 2 -> 10 (captions land on loops); spine 8 -> 2 crossings but edges_through_labels 0 -> 6 and empty space 48.6 -> 57.1 %;
   sour-taste spine crossings 1 -> 3. Pill move alone (v42-n12): T4 moved next to T1, no metric worse; widening the candidate spots
   moved T5/T6 too but raised empty space 47.2 -> 50.0 % (over the 1.0 point limit). In the final code no pill moves in any of the 12.
4. Render time (drawkit seconds auto/bands/cell/spine): irinotecan 2.1/1.0/0.5/0.6 -> 9.2/4.4/2.0/2.2 (about 4x); lipid-a unchanged.
5. Tests (run by hand, no pytest): unit tests of the pin function, a two-loop-transports test (passes on base, so it guards but does not
   prove the fix), an irinotecan cell test (longest catalysis <= 600 px; base 990). A bands version fails, so it is not in the file.

## Dead ends
- Weighting a drop corridor into the caption overlap area: no effect, the caption is free of other rects.
- Raising the corridor weight so captions move: captions then sit on loops (edges_through_labels up).
- Using my own crossing count to pick variants: disagreed with `metrics.crossings` (sour-taste spine); switched to `metrics.crossings`.
- Moving pills in the same pass as the caption rule: the combined check rejects both even where the pill move alone was clean.

## Not delivered
N2 (no pill moves in the final code); N3 in bands (910 px detour remains) and auto when it picks bands; spine N3 not tested separately.

## Open questions for the PO
- A: revisit after VIS-37 (location model rebuild) lands. Most irinotecan loop-only transports are tissue-dropped self-loops that it removes,
  so both defects may mostly vanish. Cost S: re-run the 12 x 4 kit and see what is left.
- B: caption placement rework that moves loop captions off the lines they overlap (loop legs, other edges), which removes the
  edges_through_labels cost that blocks both rules. Gain: fixes N3 in bands/spine and lets the pill move through. Cost M; touches routing
  obstacles in `draw_view`, needs the full 12 x 4 comparison and a reviewer.
- C: merge the cell-only gain now with the variant wrapper. Gain: one drawing (irinotecan cell, 5 -> 4 crossings, 990 -> 554 px).
  Cost: a 4-5-run wrapper in `draw_view` and about 4x render time on affected drawings. Not recommended.
