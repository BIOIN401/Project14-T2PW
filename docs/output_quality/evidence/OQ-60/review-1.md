VERDICT: APPROVE
Reviewed: oq/OQ-60-drawing 8d4bc9b7..83b9cfda (code), docs head abeec99e; reviewer Opus, independent, read-only. Scratch: C:/t/vis-runs/scratch/oq/review-OQ-60/

No blocking finding. The drawing reads the fields the earlier tasks write and shows them on real data. The three should-fix items below are about merging with OQ-50 and about one wrong label that can appear on data the study runs do not contain. They should be fixed or written down before OQ-50 merges, but none of them blocks this merge.

Findings (most severe first):

  [should-fix] src/t2pw/vision/drawing_model.py:435-436 and tests/test_oq_60_drawing_completeness.py:233: the place-basis mark
    (12-09 addition) reads `place_basis` from the PAYLOAD reaction row. No stage writes that key into a payload.
    OQ-50 computes it inside its own rewritten `from_payload` and puts it on the drawing-model reaction (`**tag(sp)`,
    OQ-50 drawing_model.py:802). OQ-50 also sets `left_/right_place_basis` on transport ends.
    Failure scenario: any real run today, and any run after OQ-50 merges unless the merge is done by hand, draws 0
    "place: from the pathway / not stated" marks. Test 6b passes only because it builds a payload shape that does not exist.
    The "molecule" half of the addition (transport ends whose basis is pathway / not_stated) is not drawn at all.
    RESULT 10.2 says this is deferred, but it calls the field name "matches", and that hides the problem.
    The RESULT 10.2 claim that "`git merge-tree` against the committed oq/OQ-50-one-model is clean" is now stale:
    OQ-50 committed 9be0fe1e at 11:34 today, and `git merge-tree 83b9cfda oq/OQ-50-one-model` gives a CONFLICT in
    render.py, with drawing_model.py also changed on both sides (OQ-50 rewrites from_payload).
    Fix: whoever merges second keeps OQ-50's place resolution and removes line 435-436. Rewrite test 6b to go through
    OQ-50's resolver, for example a step with no state when the pathway has a default state. Mark transport ends from
    `left/right_place_basis`. Keep only one "database name" hover line: OQ-50's `db_name` or OQ-60's UniProt
    `_hover.db_name`, not both. Also re-check the `enzymes` / `enzyme_mismatch` / `alternative_group` / `provenance`
    carry-through inside OQ-50's `split_actors` loop.

  [should-fix] src/t2pw/vision/diagram/render.py:577-580 (decorate): the whole-node mark "added from Rhea, not stated in the
    paper" is decided from the node's sub/prod lines only. Transport ends (render.py:494-500) and interaction ends
    (render.py:519-520) use the same main node.
    Failure scenario: the paper states "citrulline is exported to the cytosol" (a transport) and Rhea adds citrulline
    as a product of the only reaction that touches that cytosol node. The node then wears the "+" outline and the hover
    text says "not stated in the paper", although the paper states it. Selfcheck checks only the line-level `data-add`
    and does not catch this.
    This does not happen on the four study pathways: no db-added node there has a non-R pid in any style. I reasoned
    this from the code and did not reproduce it.
    Fix: set n.dbadd only when every edge touching n, of any kind except an inferred transport, is an added sub/prod
    line. Otherwise mark only the added lines. Add a selfcheck clause and one test.

  [should-fix] src/t2pw/vision/drawing_model.py:188 and src/t2pw/vision/generate.py:341: `report["stoichiometry_not_drawn"]`
    and `report["enzymes_not_drawn"]` are filled but never reach the SVG metadata or the kit.
    Failure scenario: a paper-stated "2 X" whose name no longer resolves to a participant is dropped, and no output
    shows that. The mismatch case is shown in the step's hover text, so only the stoichiometry case is fully silent.
    generate.py may only be edited for the selfcheck call, so this is for the orchestrator to route: either widen the
    boundary by one meta key or hand it to OQ-00c.

  [nit] render.py:592 / legend: the coefficient pill "×2" and the duplicate-step badge "×2 in data" both read "×N" and sit
    next to each other on biotin R5 and urea R3/R6. The legend explains both, but a reader can confuse them at a glance.
    Consider "2×" or a plain "2" for coefficients.

  [nit] RESULT section 2 item 6 still describes the removed "place taken from the pathway" caption and calls OQ-42 "not
    built". The banner says section 10 wins, but the stale text stays in the record.

Checked and found sound:
- Boundary: every changed source file is inside the brief's list. clean_model/ is untouched. No golden-seam file is
  edited. The only existing test edited is the pin in test_vision_diagram.py:57. It is justified: my own renders (base
  C:/t/oq/int vs head) show the fixture's auto drawing changes because unoverlap removes the bands candidate's stub
  overlap, so bands now wins the ranking. Overlaps are 0 in both. No secret, cache or quarantine-report file, and no
  new dependency.
- Field names checked against the real branches. OQ-41 (52efdf80): `flags[].flag == "enzyme_mismatch"` with `enzyme`,
  `enzyme_ec`, `anchor_ec`, the enzyme removed from `enzymes`, and `alternative_group` as an int index (0 handled).
  OQ-42 (868aa497): transport `provenance: "inferred"` and `inferred_transport.basis`. OQ-40: `completion.source`
  (rhea / rhea_generic / none), and `participants[].slot / coefficient / added / placeholder / name_at_anchoring`
  joined through `current_name`. OQ-12: `subcellular_location_is_default`. OQ-30: `stated_stoichiometry` as a
  name-to-number map. All match, except OQ-50 `place_basis` (first finding).
- Real data, my own kit run rev60-head2 (head abeec99e, clean tree, Rhea cache on, no references):
  - checks.json is byte-identical to the worker-independent base oq60-kbase2 on biotin, irinotecan and urea.
  - artemisinin's auto style moves from cell to bands. Crossings, backward arrows, overlaps and selfcheck are equal.
  - Payload-vs-drawing counts are unchanged (6 / 0 / 13 / 9, all present on the base too).
  - Selfcheck metadata `{"ok": true, "failures": []}` is embedded in all four served auto SVGs.
- Coefficients and added marks: I compared every anchored step on urea_cycle and artemisinin with the payload's
  completion and the Rhea equation (coef.py; output in coef-urea.txt). Examples: iNOS 2 arginine / 3 NADPH / 4 O2 /
  H+ -> 2 citrulline / 2 NO / 3 NADP+ / 4 H2O; CPS1 2 ATP / 2 ADP / 2 H+; DBR2 with H+ as substrate on the reversed
  record; ADS diphosphate. Every drawn number and "+" equals the payload. Paper-stated rows are unmarked. A merged copy
  that states a molecule removes the mark.
- PNGs I read myself: biotin auto, artemisinin auto, urea_cycle auto (my kit), and irinotecan with OQ-41 (worker
  evidence). The coefficients, "+" marks, "?" inferred actors, "or" pills, not-completed discs and the legend lines
  are present, legible and match the data. Side molecules stay on stubs.
- Showcase, nine pathways x 4 styles, my own render base vs head:
  - 34 of 36 SVGs are byte-identical once `<style>` is removed. The 2 that differ are enterobactin auto and bands.
  - Enterobactin's hidden view goes from 3 overlaps (cmp_1/cmp_8, cmp_9/cmp_10, cmp_9/cmp_11) to 0, measured by my
    own overlap counter, not the tree's selfcheck.
  - Every other view of every drawing has 0 overlaps on both base and head.
- Reversible vs backward: "<" has an arrowhead at the substrate end only, "<>" has both, and `reversible: false`
  overrides "<>". test_3 fails on the base, where "<" had both arrowheads. test_1 and test_4 assert data-coef /
  data-mism attributes that the base never writes.
- Focused tests run by me through the queue: tests/test_oq_60_drawing_completeness.py and tests/test_vision_diagram.py
  give 46 passed, 0 survivors (ft.log).

Not checked:
- I did not run SMOKE or the suite myself; I rely on the worker's s4 log from a clean tree.
- No live pipeline run. I did not check the BioX loss after the output stages that the worker reported for OQ-20.
- Dark theme and the html page in a browser.
- SBML stoichiometry against the drawn coefficients: the kit's "stoichiometry stated" is 0 on all four, so the SBML
  does not yet carry the numbers the drawing now shows. That belongs to OQ-70 and must close there.
- The irinotecan kit-replay PNG; I read the worker's OQ-41 version instead.
