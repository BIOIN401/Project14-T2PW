VERDICT: APPROVE
Reviewed: oq/OQ-61-ring 6b3b3a71..8e639abc (code head 281dfab8; docs-only commit after it, no src/tests change between them)

Findings (most severe first):
  [should-fix] src/t2pw/vision/diagram/__init__.py:58-59: the ring's gate runs `check_svg(ir, svg)` (and `check_svg(ir, best[3])`) OUTSIDE the
    try that guards the ring render, so the ring path is not fully fail-safe. Failure scenario: a pathway whose loop the ring can take
    (e.g. the synthetic urea) and a selfcheck that raises on the ring SVG -> `render_svg` / `drawing_geometry` raise and the pathway gets no
    drawing and no SBML at all, where the ordinary drawing would have been served. Reproduced by fault injection (reviewer probe:
    check_svg raising on a `data-style="ring"` svg -> "DRAWING BROKE"); find_loops, ring_plan and layout_ring raising were all absorbed
    (drawn as bands). Fix: move the gate (both check_svg calls, and `_score`) inside the `try`, or wrap them, so any exception = "not offered";
    add a test that monkeypatches `diagram.check_svg` to raise on the ring svg and asserts the drawing equals the ring-off drawing.
  [nit] src/t2pw/vision/diagram/render.py:2090 vs 2093-2142: comment says a pathway past RING_BUDGET is "left alone (no loop is reported)",
    the docstring says the loops found so far are returned; the code returns the partial list (may be a shorter loop than the longest). The
    walk also never prunes a path that already reuses a molecule (a path that can never close as a ring), so the budget is burned on dead
    walks: a 12-molecule payload with all 132 one-step conversions (full of 4-rings) reports no loop. Fail-safe (no ring, ordinary drawing),
    so not blocking; make comment and docstring agree, and consider pruning on molecule reuse.
  [nit] __init__.py:59: the selfcheck part of the gate is "no more failures than the best ordinary drawing", not "no failures"; a ring with
    as many (different) selfcheck failures as the best can be chosen. Consider requiring zero new failure kinds.
  [nit] RING_SHAPES "wide": its bottom row always runs leftward, so it never passes the backward gate against a 0-backward chain (RESULT
    says so); it costs one full render per loop pathway for no use today. Keep or drop, but it is dead weight.
  [nit] RESULT section 2, ceramide: the stated reason is wrong in detail. In the drawing model ceramide is one node PER PLACE (R7/R8 in the
    Golgi, R10 in the ER, R11 in the lysosome, R12 in the medial Golgi), so there is no closed walk R7-R10-R8-R11 at all; the only cycle in
    the whole step graph is the 2-step S1P <-> sphingosine pair (R9/R15). The salvage cycle is also not closed in the data: no
    sphingosine -> ceramide step exists. Conclusion (no ring, byte-identical) is right.
  [nit] RESULT open question 4 / BIG: the OQ-42-WIP urea has 132 molecule drawings, 18 under BIG (150). If the post-OQ-41/42 urea crosses
    150 the ring is never even a candidate for the one pathway the brief names; worth saying in the open question.
  [nit] branch is `oq/OQ-61-ring`, the brief names `oq/OQ-61-cycle-ring` (the dispatch prompt uses -ring; no effect).

Checked and found sound:
  - Requirement 4, byte-identity, my own runs: 9 showcase x 4 styles via kit/redraw.sh, base = my `git archive 6b3b3a71 src` copy vs head
    C:/t/oq/OQ-61 (clean, 8e639abc): 36/36 svgs byte-identical, metrics.json differ only in "seconds". Four study pathways via oqkit
    (base C:/t/oq/OQ-61-base verified at 6b3b3a71 and clean; OQ_REF_TREE = empty ref folder, labels rev61-kb / rev61-kh): auto, bands, cell,
    spine svg, served.sbml, drawing.json, checks.json, final_payload.json identical, 32/32 files.
  - Byte-identity holds by construction: ring rows are yielded after every ordinary row, `_draw` takes them only on strictly lower score,
    an explicit style never gets one, and ring_pick is None for all 13 real pathways (my own independent cycle count of the step graph:
    only 2-cycles in menaquinone, lipid-a, ceramide, ent-item6, urea, artemisinin; none of >= 4 steps).
  - Gate: crossings and backward products compared with the best ordinary row; ring otherwise wins only on lower score. Test
    test_3_a_ring_that_crosses_or_runs_backward... exercises the gate both ways.
  - Detection on small graphs (my probe): chain, reverse pairs A<->B<->C and A<->B<->C<->D, a ceramide-like hub of reverse pairs -> no loop;
    true 4-loop, 4-loop plus a reverse step, loop through ATP as main, loop of 2 reactions + 2 transports -> one loop; two disjoint loops ->
    both, longest first; transports crossing 4 times -> loop found, ring refused; extracellular loop -> refused (strip).
  - Real urea today: no ring, and the stated reason is right: the only transport in the kept model is T1 (citrulline out); ornithine is
    produced in the cytosol (R6/R16) and consumed in the matrix (R3/R13) with no transport between them.
  - Ring layout, read in PNGs (synthetic urea with regulation, tall and wide, Show and Hide views; urea with an island; cycle6; WIP urea
    forced): reads as a cycle, matrix left flowing up, cytosol right flowing down, T1/T2 on the border with ORNT1 pills, enzymes beside
    their step, side molecules outside, NOS/ODC branches outward, no overlaps (checks: node_overlaps 0, route_fail 0 in both views),
    selfcheck ok on all 8 forced ring svgs.
  - SBML with the ring forced on the OQ-42-WIP urea: 95/95 species and 24/24 reactions glyphed, compartments 10 glyphs of 12, identical
    counts to the ordinary drawing; layout name says "ring style". Auto on that payload keeps bands (ring loses the gate), as RESULT says.
  - Fault tolerance of the loop search: find_loops, ring_plan, layout_ring raising -> drawing unchanged (bands).
  - Boundary: only render.py, diagram/__init__.py, tests/test_oq_61_cycle_ring.py and docs/evidence changed; no golden-seam or other
    test edited; no cache, secret or *quarantine_report.json in the diff; no new dependency, no network, no LLM.
  - Tests: tests/test_oq_61_cycle_ring.py 48 passed (my run, queued, bounded_run + pinned_pytest, 0 survivors). The two key tests do
    test something: the urea-chosen test needs the ring candidate (absent on base), and the no-loop byte tests compare against ring_pick
    switched off.
  - Nothing invented: the ring only re-positions existing nodes; no molecule, enzyme, place or label added.

Not checked:
  - The full SMOKE suite and the 33-file focused list (worker log only: 726 passed / suite green); I ran only the OQ-61 test file.
  - The real post-OQ-42 urea (OQ-42 not merged); only the worker's WIP stand-in payload.
  - The regulation toggle clicked in a browser; I toggled the class and viewBox the same way TOGGLE_JS does and screenshotted.
  - Reviewer scratch: C:/t/vis-runs/scratch/oq/review-OQ-61/ (probe.py, probe2.py, shoot2.py, logs, probe-out/*.png).
