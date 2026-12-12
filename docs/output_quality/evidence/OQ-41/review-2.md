VERDICT: CHANGES
Reviewed: oq/OQ-41-consolidation 8d4bc9b7..6a0a4ee1 (code 502cc8af; code since review 1 = ffeccc45..502cc8af)
Reviewer: independent review 2 (Opus), 2026-12-12. Judged with the stage ON, as it will run from Sunday.
Scratch evidence: C:/t/vis-runs/scratch/oq/review2-OQ-41/ (scen.py / scen.txt, scen3.py, prov_train.py / prov_train.txt, rep.py, d1.txt, d2.txt, crop.png, m_*.png).

The merges themselves are right: no correct step is removed on the four runs, and the kit errors fall on all four. But with
the stage ON two study pathways lose something the paper states (1, 2), and two binding rulings are not fully met (3, 4).
Each fix is small.

Findings (most severe first; R = src/t2pw/service/final_payload_reactions.py):

  [blocking] 1. R:1495-1499 (merge_group, the enzyme union): a merge turns a paper-stated enzyme into an "inferred" one. The
    union only appends actors the kept row lacks. The kept row is the one with most actors, which is usually the one with the
    extra `inferred` actor, so the other copy's `extracted` row for the same enzyme is dropped from the step. Real data, kit ON:
      irinotecan APC step, CYP3A4: merged-away copy extracted 1.0, kept row inferred 0.95. Quote: "CPT-11 undergoes CYP3A4/5-mediated oxidation to APC".
      artemisinin AA <-> DHAA, AaDHAADH: merged-away copy extracted 1.0, kept row inferred 0.95. Quote: "AaDHAADH catalyzes the bidirectional conversion between AA and DHAA".
    Both kit payloads read by the oq/train-1 code (OQ-60 + OQ-70), irinotecan:
      OFF: no inferred mark on the APC step in the drawing; the CYP3A4-named APC reaction has CYP3A4 label="paper" in the SBML.
      ON:  CYP3A4 is drawn as inferred and the only APC reaction has CYP3A4 label="inferred".
    artemisinin, same way: OFF the DHAA -> AA reaction has AaDHAADH "paper"; ON the only AA/DHAA reaction has it "inferred".
    OQ-60 already has the right rule for copies (render.mark_actor: "the paper's statement wins"); the stage undoes it before the
    renderer sees the copies. Fix: when both copies have the same actor, keep the better-supported row (extracted over
    inferred, then confidence), in `enzymes` and `modifiers`. Same for the transporter union in `transports()`. Test: kept copy
    inferred, merged copy extracted, result extracted.

  [blocking for switch-on] 2. src/t2pw/vision/diagram/render.py, marker `arrs` (train render.py:3230; also at the base 8d4bc9b7:2504): a
    reversible step is drawn as a ONE-WAY arrow. The marker path already points backwards ("M10,0 L0,5 L10,10") and
    `orient="auto-start-reverse"` turns it round again, so the head points into the line and lies under the molecule box.
    Shown alone in Edge: `auto-start-reverse` gives a backwards head left of the start point, `auto` gives the right arrow (m_*.png).
    Effect of this stage: artemisinin OFF draws both AA -> DHAA and DHAA -> AA. ON draws one step with a head at DHAA only
    (kit pair artemisinin_auto.png, crop.png). A paper-stated direction disappears from the picture, and the picture
    disagrees with train's SBML (reversible="true"). The selfcheck says ok, and review 1 accepted it from the model, not the picture.
    The bug is older than this branch and is the same in oq/integration and oq/train-1, but item 8 is what makes it lose a
    direction. Fix: `orient="auto"`, plus a test on the marker. It may land here (this branch already edits render.py) or as an
    OQ-60 follow-up, but before the stage is ON.

  [blocking] 3. R:1614-1620 (enzymes_of_merged, basis `ec_not_known` / `other_ec_class_but_catalyses_no_other_step`): the ruling "a
    required co-catalyst without EC must not be read as 'or'" is met only for enzymes the quotes name (joined_by_or). An
    UNNAMED one still gets `alternative: true`. Run on this head:
      a. CYP71AV1 + CPR, no EC, quote names CYP71AV1 only: SBML name="alternative enzyme: CPR", "CPR is an alternative enzyme of this step (ec not known; ...)".
      b. the same with the true ECs (1.14.14.114 and 1.6.2.4): the same claim. CPR is the required redox partner.
      c. CPS1 (6.3.4.16) on an OTC step ANCHORED to EC 2.1.3.3, when no CPS1 step exists: CPS1 is "an alternative enzyme" of OTC.
         Brief item 3 sends this to `enzyme_mismatch`; `wrong` (R:1594) looks only at `named` enzymes.
      d. quote "The CYP71AV1/CPR system oxidizes ...": the slash is read as "or" (R:1662), so both become alternatives.
    The artemisinin paper itself uses CYP71AV1 + CPR + CYB5, so (a) is a likely extraction, though none of the four runs hits it.
    The tests test_an_unnamed_enzyme_of_an_unknown_class_stays_too... and the third case in it assert the wrong reading.
    Fix: write `alternative` only for `same_ec_class`. An unnamed enzyme of unknown or other class stays on the step with its own
    provenance and the `enzyme_not_named_in_evidence` flag, and no "alternative" claim. One whose EC differs from the anchor's goes
    to `enzyme_mismatch`, named or not. Do not read a bare slash between different names as "or" ("CYP3A4/5" is same-class anyway).

  [blocking] 4. R:1672-1675 and R:1517-1521: `reversible_evidence` is lost although a copy has the quote (ruling 2). Run on this head:
      a. item 8, first copy has only reversible: true, second has reversible_evidence "A and B interconvert": merged row has none.
      b. item 8, a copy with reversible: true whose own evidence reads "E catalyzes a reversible reaction converting A to B"
         (the shape a RAG row has): none. states_reversible returns at the flag and never reads the quotes.
      c. item 2, the kept copy has a bare reversible: true and the merged copy has the quote: none, because the block runs only `if not kept.rev`.
    On train the label is `paper` only beside that quote, so in (a) to (c) the SBML will say reversible="false", "the paper did not
    state a direction". In (c) the merged-away copy alone would have been written reversible="true", so ON is worse than OFF.
    Fix: whenever the merged row ends up reversible and has no reversible_evidence, use reversible_quote(cl) in both paths.

  [blocking for merge] 5. The branch conflicts with oq/integration and oq/train-1 in vision/drawing_model.py and vision/diagram/render.py
    (git merge-tree). OQ-60 already reads `alternative_group`, draws "or" between the enzymes, and its selfcheck demands it.
    This branch draws an "alternative" badge from its own `alternative` dict. Keep OQ-60's version and drop the two vision edits here:
    on the kit's ON payload train already draws Arginase-1 "or" ARG2 with ARG2 marked inferred, which meets ruling 1. The drawing
    test must then assert "or"; the SBML part merges by itself and is still needed (train's SBML has no alternative mark).
    Suite, kit and pictures have to be re-run on the merged tree: none of the evidence so far includes OQ-60, OQ-61 or OQ-70.

  [should-fix] 6. merge_group (R:1482-1523): other stated fields of a merged-away copy do not reach the kept row. Run: copy with
    stated_stoichiometry {"ATP": 2} and stoichiometry_evidence "two ATP molecules" merged into one without: both gone from the step
    (only in the quarantine record). OQ-60 and OQ-70 read these fields, and CPS1 "two ATP" is this very case. The four runs predate
    OQ-30, so no kit run can show it. Must land before OQ-30 and this stage run together.

  [should-fix] 7. src/t2pw/clean_model/export/sbml.py:703: the note says "it is stated for the step" for every alternative. For ARG2 the
    opposite is true: it is there because no quote of the step names it (provenance inferred). Word it from the basis and provenance.

  [nit] 8. evidence/OQ-41/r3/urea_cycle.alt.txt shows Arginase-1 basis=None; the committed code writes same_ec_class (kit ON payload). Stale file.
  [nit] 9. biotin ON: the SBML keeps only the misspelt "dethibiotin" and "7-keto-8-aminopelarogonic acid" (OFF had both spellings). OQ-50's entity merge.
  [nit] 10. review 1 nits 2 and 3 stay open (KNOWN_ISSUES; the reversible AA/DHAA step carries the P26L mutant's name).

Rulings:
  (1) ARG2: met on the urea run. It stays on the arginase step with its evidence, provenance inferred, confidence 0.9, marked in drawing and SBML.
      The test claim is true: I ran test_oq_41_alternatives.py on an archive of 3ef9fd9b through the queue (rv41-old): 8 failed, 2 passed
      (the two are idempotence and the biotin name). No enzyme is invented. The co-catalyst half is NOT met: finding 3.
  (2) reversible_evidence: written on artemisinin with the verbatim quote, and train's SBML then says reversible="true", directionStated true and prints the
      quote. Lost in three cases: finding 4. OQ-43: combines by union with train's KEYS (keep reversible_evidence, stoichiometry_evidence,
      stated_stoichiometry and train's from_raw). `direction` "<>" is not in sbml._direction's True set; harmless, reversible is read first.
  (3) biotin name: the explanation in RESULT 13.3 is right. "uptake" is the kept row's own name, with the kept row's states (extracellular ->
      S. aureus intracellular); the paper uses "uptake" and "import" for BioY; both quotes are on the row and the other copy is in the report. No defect.
  (4) no regression with the stage ON: not met, findings 1 and 2.

Review 1 findings: the false equivalence claim is corrected. KEYS is closed by OQ-70 on train (checked on the ON payload). Comments, `via` lists,
  RESULT sections 5 and 10, the transport name and anchoring_rounds are closed in code or docs, with tests where code changed.
  Equivalence with the stage ON still fails one test (recorded payload); the RESULT says so and the PO has to decide before the default flips.

Biology of the merges (kit ON against OFF, all four read row by row):
  urea: NAGS, CPS1, OTC and ARG1 copies merged; stray AMP on CPS1 flagged; wrong "arginine => fumarate (ASL)" removed, real ASL step kept. Left for
    the state merge (OQ-50): a second CPS1, OTC and ARG1, two lumped ASS1/ASL rows (flagged), and CPS1 still drawn as catalyst of OTC.
  biotin: BioF, BioA, BioD and BioB copies merged, the fuller copy kept (SAM, methionine); 4 imports to 2. Right.
  irinotecan: CES2/CES1 and CYP3A4/CYP3A5 are true alternatives. Right, except finding 1.
  artemisinin: lumped AD => AO removed, both parts kept; AA <-> DHAA is stated as bidirectional. Right, except findings 1 and 2.

Checked and found sound: logs OQ-41-r3-s (HEAD 6a0a4ee1, clean; 511; 2/8/4/24; 8/14/6; 456 + 1 skipped; 85; 0 survivors; stage OFF) and OQ-42-r2-f (124 passed);
  kit numbers as reported (15->8, 39->37, 30->25, 74->68); no golden-seam file, cache, secret or quarantine report in the diff. The vision and SBML
  edits are outside the brief's boundary but the ruling asks for them.

Beside the task: the biotin kit payload calls biotin "glycogen" (OFF and ON, wrong database row 20). Known in the LEDGER, not from this branch.

Not checked: the merged tree (conflicts, finding 5); the nine older pathways; SMOKE, vision and web with the stage ON; live network behaviour;
  the pre-freeze rollback path; the reversible arrow as a picture on train (same marker line, proven alone and on this branch's kit picture);
  the reference score (the kit ran without references).
Rule slip of mine: one shell line ran `python -I -` by mistake. It did nothing and hung; I stopped that task and confirmed both PIDs were gone.
