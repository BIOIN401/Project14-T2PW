VERDICT: APPROVE. The should-fix of review 4 is closed exactly; it is no longer a gate before `T2PW_CONSOLIDATION` is set ON.
Reviewed: oq/OQ-41-consolidation 9c14489d..b862806a (code 0d7a3e58; docs b8de8dde, b862806a)
Reviewer: independent delta review 5 (Opus), 2026-12-12.
Scratch evidence: C:/t/vis-runs/scratch/oq/review5-OQ-41/ (t.sh, r5.py, scen1/2/3.txt = old / head / trial merge, kit5.py); queue log C:/t/vis-runs/logs/oq/rv41r5.log.

Findings (R = src/t2pw/service/final_payload_reactions.py). None is blocking:

  [should-fix, outside this branch, not new] 1. src/t2pw/vision/drawing_model.py:431 with vision/diagram/render.py:3515 (line on the trial merge): a bare `reversible: true` with no quote is
    still drawn "<>", and the legend says "reversible step (stated by the paper)". The SBML of the same row says reversible="false", directionStated=false, and the new flag's
    own review text says "the paper does not say it is reversible". Scenario: A to B with the bare flag, B to A without. Drawing: A "<>" B and B ">" A. SBML: two one-way reactions.
    The same is true with the stage OFF and on the old code, and also on the trial merge with OQ-43 (OQ-43 changes the SBML side only). No real payload reaches it today.
    It belongs to the OQ-60 / OQ-43 rule: draw "<>" as stated only when `reversible_evidence` is there.
  [nit] 2. R:1763 `if quote:` is always true now (the outer condition already asks for it). Dead test, harmless.
  [nit] 3. tests/test_oq_41_alternatives.py:323-333 checks the rows, the flags and the report, not "two reactions in the SBML" as review 4 asked. I ran it: two reactions in the SBML, two steps in the drawing.
  [nit, docs] 4. RESULT section 17 says the drawing "shows two arrows". Exactly: two steps, and the one with the bare flag has two arrowheads (finding 1).

Is the should-fix closed:
  Code: `resolve_pair` merges only when `found and quote`. The only outcome that changed is "a bare flag, no quote in either copy, no paper sentence". When a quote exists the path is the old one, line for line.
  Callers: `resolve_pair` has one caller, `opposite_directions`; `states_reversible` has one, `resolve_pair`. `reversible_quote` is also used by `carry_reversible_quote` (same-direction copies), unchanged.
    Both rows go in `used` before the call, as before, so a kept pair is not paired again with a third row. That was already so for pairs that stay.
  12 scenarios on old, head and trial merge. Five changed old to head, all of the intended kind: bare flag on a; "<>" on b; flag on both; flag plus an "irreversible" sentence; flag plus a
    blank `reversible_evidence`. In a sixth (plain copy, bare copy, opposite) the two same-direction copies still become one and the opposite step now stays. All give two rows, two drawn steps, two SBML reactions.
    Unchanged: no flag (two rows); paper sentence, evidence quote, or the evidence field on either copy (one step, SBML reversible="true" with the quote); a quote that only a third copy has (one step).
  Every scenario is idempotent: the second run changes nothing.
  Flag: `stated_in_both_directions` is on both rows (`flags` and `review_reasons`) and in the payload's report `final_payload_consolidation.flagged`. It is NOT in the drawing model or the SBML, as for
    every item 8 pair before this round. So it reaches the report, not the reader of the picture.

Kit checks: keeping both rows raises no `duplicate_step`, `duplicate_step_main` or `repeated_row` finding. The check's key is (left, right, place) with the sides in order (output_checks.py:913), and I ran
  `invariants` on every scenario: none. In oqkit-oq41-r4on no study pathway has a bare-flag pair: the only reversible row in the four is artemisinin "AA to DHAA", with its verbatim quote, already one
  step. 0 `stated_in_both_directions` flags. The one `duplicate_step` error there (urea ARG1, two cell-type states) is a same-direction pair and has nothing to do with this change.
Payload scan repeated: 663 files, 8827 rows, 7 reversible rows, 0 bare flags with an opposite step. The 3 rows without `reversible_evidence` carry a `reversible_basis`: this stage wrote them in earlier rounds.

Tests (my queue job, 0 survivors):
  old code 9c14489d with the new test file: 1 failed (exactly the new test, 1 row where 2 are asked), 19 passed.
  HEAD b862806a, pinned: alternatives, consolidation, OQ-60, OQ-70, OQ-70b = 161 passed. Worker's log r7: 202 passed on clean 0d7a3e58, which also covers OQ-18 and OQ-40.
  Trial merge with oq/train-1 e7be47e9 (contains OQ-43 and the older oq/integration df666139): the same five files plus OQ-43, OQ-71 and OQ-71b = 469 passed. Scenario output is identical to HEAD.
  Edited test: the removed last case of the paper-sentence test pinned the old behaviour (bare flag merged); the change is the one review 4 asked for and RESULT section 17 lists it.
Merges: `git merge-tree --write-tree HEAD <b>` exits 0 for oq/integration (df666139, and 36be5f1e, to which it moved during this review), oq/train-1 (e7be47e9 and 36be5f1e) and oq/OQ-43-reaction-keys (c69da7fe).
RESULT section 17: matches the diff, states the choice and its cost, and lists what was not run. The delta has no golden-seam file, cache, secret or quarantine report.

Other gates before ON, not changed by this round: OQ-72 (two arrowheads) and the product owner's decision on the recorded-payload equivalence test.

Not checked: SMOKE, golden, vision and web suites on this head or on a merge (the usual post-merge SMOKE is still needed); (36be5f1e has the same `src` and `tests` as the tested e7be47e9);
  a new kit run (the kit output I read is from code 7a6e2111); a rendered picture (I read the drawing model); live runs.
