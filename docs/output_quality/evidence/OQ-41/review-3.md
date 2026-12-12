VERDICT: CHANGES
Reviewed: oq/OQ-41-consolidation edd859a2..7a6e2111 (round 4 = 6a0a4ee1..fe13d683, merge 6dbb18d0)
Reviewer: independent review 3 (Opus), 2026-12-12. Judged with the stage ON, as it will run from Sunday.
Scratch evidence: C:/t/vis-runs/scratch/oq/review3-OQ-41/ (scen.py/.txt, ab.py/.txt, post.txt, post70.txt, bare.py); queue job log C:/t/vis-runs/logs/oq/rv41r3.log.

All four study pathways are right with the stage ON, and every review-2 case as written there is fixed. One blocking finding is left: the "or"
ruling still leaks into the SBML through `alternative_to`. It is a one-line fix plus a test; a delta check of that fix is enough, no new full review.

Findings (most severe first; R = src/t2pw/service/final_payload_reactions.py):

  [blocking] 1. R:1654, 1663, 1665 (`alt_names`): an unnamed enzyme is marked as the alternative of EVERY named enzyme of the step, not only of those
    in its own EC class. This is review 2 finding 3 (a required co-catalyst read as "or") in the one field that was not narrowed.
    Run on this head: quote "CYP71AV1 and CPR oxidise arginine", CYP71AV1 (1.14.14.114) and CPR (1.6.2.4) named, CYP76 (1.14.14.1) unnamed and inferred:
      SBML note: "CYP76 is an alternative enzyme of this step to CYP71AV1, CPR: ... because it is of the same enzyme class"; annotation to="CYP71AV1, CPR".
    CPR is the required redox partner of both, and is not of that class. The drawing (group 0 = CYP71AV1, CYP76) does not say this, so the two outputs
    also disagree. By the code it is the same when CPR has no EC. The loop at R:1689 then keeps the wrong list (`a.get("alternative_to") or others`).
    None of the four runs hits it (each has one named class). A quote naming CYP3A4 and its reductase, with CYP3A5 inferred, would.
    Fix: alternative_to = the named enzymes whose class equals this enzyme's class (`klass(self.actor_ec(n)) == klass(ecs)`), in the mark and the report.
    Test: the case above; assert CPR is in no `alternative_to` and not in the SBML `to`.

  [should-fix, before the stage is ON] 2. R:1707-1713 and R:1750-1762: a bare `reversible: true` on one copy stops the search before the paper text is read.
    Run on a trial merge with oq/OQ-70b-agree, two stated directions, paper text "The conversion of MolA to MolB is reversible.":
      no flag on either copy: one step, reversible_evidence = that sentence, SBML reversible="true" (right);
      bare flag on one copy:  one step, no reversible_evidence, SBML reversible="false": the second stated direction is gone from the SBML.
    So the copy that says more gives the worse result. The paper text does reach the stage (ctx["paper_text"], final_payload.py:369).
    Fix: when no copy has a quote, look for the paper sentence too. If there is none either, keep both rows and flag them (item 8: one reversible step
    only if the paper states it), or have OQ-70 read the two merged directions as stated. The test at
    test_oq_41_alternatives.py "a_bare_direction_field_has_none" asserts today's behaviour for that last case. None of the four runs hits this.

  [should-fix, docs] 3. docs/output_quality/results/OQ-41.md section 0 item 3 (line 18), lines 65, 130, 164 and 262 still say that ON removes ARG2 from the step
    and lowers the urea stated recall. That has been false since round 3. Section 0 is what the product owner reads before switch-on: mark it closed.

  [nit] 4. R:1202 `_support`: every provenance except "inferred" counts as paper-stated. An `extracted` 0.9 row loses to a `default` or `db` row of 1.0, and a tie keeps
    the kept row. I counted the actor rows of 101 real payload files: only extracted, inferred or none occur, so no real output changes.
  [nit] 5. R:1213 `_union_actors` keys on (name, role); the transporter union keyed on the name alone before round 4. One transporter with a role on one copy and none
    on the other is now listed twice (run: SLC twice). For enzymes the same shape gives "ARG1 is an alternative enzyme of this step to ARG1". 0 cases in the 101 files.
  [nit] 6. The SBML calls one enzyme by two names: name="alternative enzyme: ARG2", but to="ARG2 complex" on Arginase-1.
  [nit] 7. Same-class subunits that are both required (both named, same EC) still read as "or". That is brief item 3 as written; worth a line to the product owner.
  [nit] 8. R:1755 `kept =self` spacing.

Review-2 findings, one by one (old = the d9e1240e code; new = head; the same inputs run on both by me, ab.txt):
  1 provenance on merge: CLOSED. Old CYP3A4 inferred 0.95, new extracted 1.0. Kit ON: irinotecan CYP3A4 (APC step) and artemisinin AaDHAADH are extracted 1.0; the
    irinotecan picture has no "?" mark on CYP3A4. Transporters use the same code. Tests fail on the old code.
  2 reversible drawn one-way: OWNED by OQ-72; the RESULT says so (section 14). Round 4 changes nothing there. The ON picture still shows one head on R1, and
    without OQ-70 the ON SBML of artemisinin says reversible="false". With OQ-70b merged (my trial) it says reversible="true". Both must be in before ON.
  3 co-catalyst as "or": the four cases a to d CLOSED (no mark, no mark, enzyme_mismatch, no mark), tests fail on the old code. Residue: finding 1 above.
  4 reversible_evidence: a, b and c CLOSED (old None, new the quote), tests fail on the old code. Related new case: finding 2 above.
  5 conflicts with integration: CLOSED. src/t2pw/vision is byte-equal to oq/integration; OQ-60's "or" is kept. 6dbb18d0 keeps both stages, order
    chebi_crosscheck, reaction_anchoring, reaction_consolidation. That order is right, and the OQ-18 test edit only adds the third name.
    `git merge-tree --write-tree HEAD oq/integration` is clean (rc 0); also clean against OQ-70b-agree, OQ-72-arrowheads and train-1.
  6 stated stoichiometry carried: CLOSED, test fails on the old code. 7 SBML wording: CLOSED. 8 stale file: replaced. 9 and 10: open as stated, not this task.

ARG2 ruling (binding): MET in both outputs of the kit run oqkit-oq41-r4on.
  Drawing (urea_cycle_auto.png): step R6 has Arginase-1, and ARG2 on a dashed line with the "or" badge and the "?" mark. SBML r_6: both are modifiers, ARG2 with
  name="alternative enzyme: ARG2", to="Arginase-1", provenance inferred, confidence 0.9. The tests depend on the change: with the stage's marks switched off, the same
  payload draws no "or" and the SBML has no alternative (scen.txt case 7). The drawing test itself passes on d9e1240e, because round 3's marks and OQ-60 were already there.

Urea numbers, explained:
  errors 25 (r3 ON) to 28 (r4 ON): three more self-check errors, all in the `spine` style (overlapping H+ pairs, one line through a box). They come from the merged
    vision code (OQ-60/OQ-61), not from this stage: the r3 ON payload drawn with this head's vision gives the same 5 spine failures, and so does the r4 payload with
    every alternative mark removed. The r3 and r4 ON payloads differ only in a chebi_crosscheck note and an empty report list.
  payload vs drawing 13 (OFF) to 15 (ON): spine self-check rows only (3 OFF, 5 ON). Not a loss: every substrate, product and enzyme of the payload is in the drawing
    model, OFF and ON, on all four pathways (urea 96 of 96 participants, 21 of 21 enzymes), and bands, cell and the delivered auto drawing pass the self-check.
    The spine style for urea is a little worse ON than OFF; that belongs to the spine layout owner.

Biology, kit ON against OFF, every row read:
  urea: NAGS, CPS1, OTC and ARG1 copies merged, stray AMP flagged, "arginine => fumarate (ASL)" removed, the true ASS1 and ASL steps kept. Better. Still there for OQ-50:
    a second CPS1, OTC and ARG1, two flagged lumped ASS1/ASL rows, CPS1 as an inferred catalyst of OTC on the copy that has not merged.
  biotin: 9 steps to 5, 4 imports to 2, SAM and methionine kept. Better. (Biotin is called "glycogen" OFF and ON: known, not from here.)
  irinotecan: CES2/CES1 and CYP3A5/CYP3A4 each one step with a true "or". Better.
  artemisinin: lumped AD => AO removed with both parts kept; AA <-> DHAA one step with its verbatim quote. Right in the payload; right in the outputs only with OQ-70 and OQ-72.

Gates before the stage is ON (not for the merge, the stage is OFF in code): finding 2, OQ-70, OQ-72, and the product owner's decision on the recorded-payload
  equivalence test, which still fails with the stage really ON (RESULT section 0 item 2).

Checked and found sound: suite log OQ-41-r4-s (HEAD 7a6e2111, clean; 511; 2/8/4/24; 8/14/6; 456 + 1 skipped; 85; 0 survivors; stage OFF); my queue run on 7a6e2111: 164 passed
  (alternatives, consolidation, OQ-60, OQ-18). Errors OFF to ON: 15->8, 39->37, 30->28, 74->68. No golden-seam file, cache, secret or quarantine report in the diff.
  The sbml.py edit is outside the brief's boundary but the ARG2 ruling needs it.

Not checked: SMOKE, vision and web with the stage ON; the nine older pathways; live network behaviour; the pre-freeze rollback path; an external SBML validator; the
  reference score (the kit ran without references). My pytest run of the new test file on the old code was refused (a scratch archive is not a checkout, exit 98), so for that
  I rely on my ab.py comparison and on the committed log r4/old-code-d9e1240e.log (11 failed, 6 passed), which I read.
