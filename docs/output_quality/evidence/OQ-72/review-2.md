VERDICT: APPROVE
Reviewed: oq/OQ-72-arrowheads 7333dfc6..15e95b2f (code head 804610c4)

No blocking finding. B1, B2, S1 and S2 of review 1 are closed. I checked each one by rendering and looking at the pictures.

## Findings (most severe first)

**[should-fix] `src/t2pw/vision/diagram/render.py:3507`: the legend says "reversible step (stated by the paper)" for every `<>` step, also when no quote exists.**
Failure scenario, on a saved payload (`C:/t/vis-runs/out/oq/oq41-kit-on/artemisinin/final_payload.json`, step 1: `direction "<>"`, `reversible true`, no quote): the drawing's
legend says "stated by the paper", while the SBML `r_1` of the same export says `directionStated=false`, label `inferred`, "it is not a paper-stated direction". The text is older
than this branch (OQ-60) and the RESULT lists it as open question 1(c), so it does not block. But it is now a contradiction between the two deliverables, and OQ-41 is a real
writer of it: `states_reversible` says a direction field alone can give a `<>` with no quote. Fix: say "(stated by the paper)" only when every `<>` step drawn has its
quote, else "reversible step". The drawing model must carry the flag. Do it before or with the OQ-41 merge.

**[should-fix] `src/t2pw/vision/drawing_model.py:72-76`: an unquoted `reversible: true` is dropped without a record.** The base drew such a step two-way; it is now one-way
in both outputs, which is the right reading. But the drawing report has no entry for it, and the SBML writes the same note as for a step that says nothing ("the paper did not state
a direction"). Review 1 asked for it to be recorded "not silently" (REVIEW.md item 8). One report row, and a reversibleNote that names the unquoted value, is enough.

**[nit] The drawing and the SBML read the quote by different tests.** The drawing accepts any non-empty value (`str(evidence).strip()`), the clean model only a string (`model.py:411`).
`reversible_evidence: ["..."]` (a list) gives `<>` in the drawing and one-way in the SBML (reproduced). `drawing_vs_sbml` reports it as an error, and no writer found produces a list.

**[nit] `direction` spelled `<->` or `bidirectional` is drawn forward** (`drawing_model._direction` knows only `<>`, `<=>`, `both`, `reversible`). Older than this branch; both outputs agree.

**[nit] RESULT section 9 and section 2 say the `startHead` rotation was never seen in a viewer.** It now has been (below). Section 3's "none of the study payloads states a direction" is
true for `oq-wA2`; the OQ-41 and OQ-42 artemisinin payloads do state one.

## Review 1, finding by finding

- **B1 closed.** I opened the SBML in sbmlnetwork (a Render viewer) and looked at the PNGs: the A-B-C-D chain with ATP / ADP stubs, enterobactin and artemisinin with mixed
  directions, and the OQ-42 artemisinin payload unedited. `>`: one head, at the product. `<>`: a head at each end. `<`: heads at the substrates only. Every `startHead` points out of the
  line at the molecule, side molecules included, and each picture matches the drawing step by step. `drawing_vs_sbml` reads these heads; its new test demands the startHead
  and the missing product head, which the old fixed `endHead` styles cannot give.
- **B2 closed.** Unquoted `reversible: true` (also with a blank quote) is one-way in the drawing and `reversible="false"` in the SBML. `tests/test_oq_70_sbml_completeness.py` is
  identical to the base. The `test_oq_60` test 3 edit adds only the quote to the fixture; all its assertions are unchanged, and the unquoted case is now asserted one-way in
  `test_oq_72`. It does not weaken the test. Unquoted `direction: "<>"` / `"both"` is drawn two-way as in OQ-60, and the SBML follows with label `inferred` and a note.
- **S1 closed.** `direction "<"` with a quoted `reversible: false` gets label `inferred`, not `paper`. A quoted reversible step gets `paper`. `unknown` no longer appears.
- **S2 closed.** Compared base and head crops of enterobactin R5: the ATP head is there and clear of the border, like the pyrophosphate head.
- **The extra exporter change (804610c4) is no invention risk.** For a payload, `Reaction.from_raw` (`model.py:411`) is the only place that labels `reversible` `paper`, and only beside a non-empty
  string quote. So "paper-labelled" and "has its quote" are the same thing. Only a hand-built model (the test fixture) reaches the other case.

## Checked and found sound

- **Drawing against base, unedited**: biotin, irinotecan, urea_cycle, artemisinin, enterobactin, chlorophyll, four styles each: the SVG is identical apart from the `arrs` marker; crossings,
  self-check and `drawing_vs_sbml` findings are the same.
- **Same six with every step forced `<>`**: crossings, styles and self-check failures no worse in any style; only edge length drops by about 2 px a line, and artemisinin loses one node / edge
  overlap. I looked at the pictures of all six (enterobactin, chlorophyll and artemisinin with mixed directions): heads at the right ends, nothing worse than base.
- **A real two-way step**: the OQ-42 artemisinin payload, step 1, quote "AaDHAADH catalyzes the bidirectional conversion between AA and DHAA": two heads in the drawing and in the SBML viewer,
  `reversible="true"`, label `paper`, quote written.
- **Merged copies**: the direction is part of the merge key, so one junction never holds two directions; each merged member gets the right heads.
- **Rhea ids**: 18 (biotin 2, irinotecan 0, urea_cycle 14, artemisinin 2), base 0. Each equals its own step's completion record.
- **libsbml consistency check**: 0 errors on nine files (the four study files, the two small ones, two mixed-direction ones, the OQ-42 one).
- **Tests (read, not rerun)**: `OQ-72-s3` on a0405339 (docs only after the code head): SMOKE 511, golden 2 / 8 / 4 / 24, equivalence 8 / 14 / 6, vision 461 + 1 skipped, web 85, all passed.
  `OQ-72-f4`: 226 passed. Zero survivors in both. The committed logs equal the originals.
- **Boundary and hygiene**: `sbml_layout.py` is outside the written brief; review 1 asked for it to be widened and the RESULT says it was. No golden-seam file, cache, secret or quarantine
  report in the diff, no new dependency, no LLM or network call. Trial merge with `oq/integration`: no conflict.

## Beside the task (older than this branch)

- **biotin R1 loses a visible arrowhead today.** In the bands drawing of the real `oq-wA2` payload the diphosphate head (a product) is hidden under the pimeloyl-CoA box, and the ATP line runs under pimelic
  acid: the side-molecule row is too close to wide molecules. Same on the base. No check sees it: the new self-check reads the marker, not what a box paints over it. Needs a layout task
  (and a check "an arrowhead is covered by a node"). Picture: `C:/t/vis-runs/scratch/oq/OQ-72-review2/shots/biotin-r1-base.png`.
- Review 1 says no saved payload has a direction or a reversible value. Five OQ-41 / OQ-42 artemisinin payloads do.
- KGML still reads only a quoted `reversible`, so an unquoted `<>` step is irreversible there. Not a deliverable.

## Not checked

- Ring style with mixed directions: not rendered again (review 1 did); the later change to the drawing code is the stub clearance and the quote rule only.
- COPASI or another Render viewer: only sbmlnetwork.
- The other showcase pathways (seven) against the base.

Rule slips (mine): one shell pattern search of mine hung for 400 s; I stopped it, no process of mine is left. Several single renders ran one after another while other jobs held the heavy lock.

Scripts and outputs: `C:/t/vis-runs/scratch/oq/OQ-72-review2/` (`three.py`, `draw2.py`, `cmp.py`, `netdraw.py`, `dirs.py`, `lib.py`).
