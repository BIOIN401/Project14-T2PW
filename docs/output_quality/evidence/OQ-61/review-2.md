VERDICT: APPROVE
Reviewed: oq/OQ-61-ring 8e639abc..6f05ea0d (round 2 d169abd7, merge 1c5433c2), plus the whole OQ-61 delta 7f51caea..6f05ea0d
Findings (most severe first):
  [should-fix] render.py find_loops (`ins` / `outs` loop): the stated direction is ignored. A step stated `<` is followed substrate -> product, so steps that do NOT close are called a loop.
    Scenario: cycle(6) with step 3 `direction: "<"` (m3 -> m2) gives loops [6], "ring" chosen, selfcheck ok; also with 3 of 6 steps `<`, and for urea and cycle(4). Breaks requirement 1 and
    "direction consistent". Latent: 0 of 114 directions in the nine showcase inputs are `<`. Fix: a junction with `dir == "<"` is no link (or swap its ins / outs); test: cycle(6) with one `<` -> no loop.
  [should-fix, NOT from OQ-61: there since V3 b1641869, already on oq/integration, every style] render.py marker `arrs`: its triangle points backward AND has `orient="auto-start-reverse"`, so it is flipped
    twice: the substrate-end arrowhead points the wrong way and is hidden under the molecule. Scenario: beta <> gamma is drawn exactly like beta -> gamma; gamma < delta shows no arrowhead at all; the legend
    shows two right-pointing heads for "reversible". Selfcheck reads attributes only, so it passes. Every reversible step OQ-30 will state is drawn one-way. Fix: path `M0,0 L10,5 L0,10 z`, refX 9
    (tried in scratch, reads right). No current pathway uses it in the drawing (0 in 13). Needs an owner now (OQ-62, or here: the file is in this boundary).
Checked and found sound:
  - Review-1 should-fix closed. I injected exceptions in find_loops, ring_plan, layout_ring (2 kinds), render(ring), svg_layout_metrics(ring), check_svg(ring), check_svg(any), _score(ring): render_svg equals the
    ring-off drawing each time and drawing_geometry serves bands. Control, 281dfab8: the check_svg and _score cases lose the drawing.
  - Selfcheck gate is strict (`fails and fails >= fails_best`); loops_truncated is set and named in the reason. By reading, the three new tests fail on the old code.
  - Merge: `git merge-tree` of both parents gives exactly the committed tree (e706d8b8), no conflict, no hand-edited hunk; the OQ-61 src/tests lines are the same before and after; selfcheck.py is OQ-60's, untouched.
  - Requirement 4: I re-hashed the outputs. Redraw b3 (7f51caea) vs h4 (1c5433c2) 36/36 svgs equal; study kit 40/40 files equal (svgs, served.sbml, drawing / checks / payload json); no ring in any of them.
  - Final OQ-60 marks on a ring (coefficient, Rhea addition, inferred enzyme and transport, place basis): selfcheck ok, PNG read, all shown; only the reversible arrowhead is missing (finding 2).
  - Same svg hashes in two processes; the model is not mutated; boundary kept; no cache, secret, golden-seam or other test file in the delta.
Not checked:
  - I ran no pytest and made no redraw or kit run; f3 (772 + 1 skipped) and s3 (SMOKE 511, 0 survivors) are read from the logs. Directions in the four study payloads were not counted.
  - The real post-OQ-42 urea. The regulation toggle in a browser. Scratch: C:/t/vis-runs/scratch/oq/review-OQ-61b/ (probe.py, rev.py, shots/, shots2/).
