VERDICT: CHANGES
Reviewed: oq/OQ-41-consolidation 8d4bc9b7..ffeccc45 (code last changed ca0c8a30)
Reviewer: independent review (Opus), 2026-12-11. Evidence of this review: C:/t/vis-runs/scratch/oq/review-OQ-41/ (rv1.log, rv2.log, anchored/, plain/).

The code is sound on the hard gate and on the brief's eight items. Two things block: a false verification claim in the
RESULT about the default-path equivalence test, and an SBML regression that the stage causes once switched on. The first is
a doc fix. The second need not be fixed in this branch (the stage is OFF in code), but it is a hard precondition for setting
T2PW_CONSOLIDATION=1 anywhere.

Findings (most severe first):

  [blocking] docs/output_quality/results/OQ-41.md sections 3 and 9 (rows oq41-on1, oq41-s3on): the claim "On the present
    head with T2PW_CONSOLIDATION=1, that file passes ... the old s1 failure is gone on this head" is false. The equivalence
    harness clears every T2PW_* variable before the run (tests/equivalence/llm_replay.py:69 ENV_PREFIXES, apply_env:140-142,
    called by harness.replay_env), so the exported switch never reaches the stage: oq41-on1 and the eq-* part of oq41-s3on
    are OFF runs. Reproduced on a full git-archive copy of ca0c8a30 whose consolidation_enabled() also reads RV41_FORCE (a
    variable apply_env does not clear): control 6 passed; T2PW_CONSOLIDATION=1 exported 6 passed (the author's method);
    RV41_FORCE=1 (stage really ON) 1 failed, 5 passed:
    test_the_app_payload_is_the_recorded_live_payload_plus_the_final_payload_title (leaf sets differ). Failure scenario:
    the PO or kit turns the switch on, or flips the default, believing equivalence holds; it does not. Fix: correct RESULT
    3 and 9 to say the ON equivalence failure still reproduces and why the env method cannot show it; flipping the default
    still needs the recorded payload's expectation changed (a PO-visible decision).

  [blocking for switch-on; follow-up allowed, not in this branch] item 8 / the reversible union (final_payload_reactions.py
    1517-1518, 1660-1662): with the stage ON, artemisinin's two paper-stated directions become one row with direction "<>"
    and reversible true. The drawing reads "<>" (vision/drawing_model.py:67-69) and draws one reversible step; the SBML
    ignores both fields (clean_model/model.py:385 Reaction.KEYS lacks direction and reversible, so sbml.py:689-698 sees
    neither) and writes one reaction reversible="false" AA -> DHAA. Checked on the kit outputs: OFF served.sbml has r_1
    AA->DHAA and r_2 DHAA->AA; ON served.sbml has only r_1, reversible="false"; the ON final_payload has direction "<>",
    reversible true. So the stage drops a paper-stated direction ("bidirectional conversion between AA and DHAA") from the
    SBML and makes drawing and SBML disagree. The KEYS gap is pre-existing and outside this boundary, but this stage is
    what turns a representable fact (two rows) into an unrepresented one. Decision: a follow-up (OQ-70 or a small
    clean_model task: add "direction" and "reversible" to Reaction.KEYS, plus a test that a merged reversible step labelled
    paper writes reversible="true"; note sbml._direction's True set has "<->" but not "<>", harmless only because
    reversible is read first) that MUST land before T2PW_CONSOLIDATION=1 is set in the kit or the server. Record that gate
    in the LEDGER. The alternative inside this boundary is to keep both rows on item 8 until then.

  [should-fix] final_payload_reactions.py:1164 and 1961: the comment and docstring say the kit and the server environment
    set T2PW_CONSOLIDATION. Neither does (C:/t/vis-runs/oqkit/oq_run.py:24-25 sets only T2PW_RHEA_ANCHORING; RESULT 3 says
    so itself). Fix the wording ("must be set by").

  [should-fix] final_payload_reactions.py:1884-1886: references in evidence_checks[].via are rewritten only when via is a
    string. The only producer writes a list (final_payload_evidence.py:315, step_skips_intermediate: via=[a, b]); the test
    builds a string via (tests/test_oq_41_consolidation.py:528), so it tests a shape that does not occur. Failure scenario:
    a lump kept with lumped_step_parts_in_other_state carries via ["P", "Q"]; P is merged into a renamed row; via keeps
    the dead name "P". Fix: rewrite each string of a list too; test with the list shape.

  [should-fix] RESULT section 5, artemisinin: "ADH1 reaction ... both directions stay and are flagged (question 1)" is
    false. Nothing is flagged on artemisinin (report flagged: [] in both modes): "artemisinic alcohol" and "artemisinol"
    are not same_molecule until OQ-50, so opposite_directions never pairs them. Also section 5 irinotecan: the kept APC row
    ends up named "CYP3A4-mediated oxidation of irinotecan to APC", not the CYP3A5 name. Section 10: the OQ-40 test edit
    was handed on by the LEDGER (2026-12-10 20:08), not named by the brief.

  [nit] transports(), urea: the kept citrulline transport is named "... from hepatocyte mitochondrial matrix state to
    hepatocyte cytosol state" but its states are "mitochondrial matrix state -> cytosolic state" (best name taken from the
    other copy). Name and states disagree.
  [nit] the new quarantine reasons consolidated_lumped_step and contradicts_enzyme_anchor are not in
    app/reaction_evidence.py KNOWN_ISSUES, so the evidence table shows them as "unclassified".
  [nit] artemisinin item 8 merge: the reversible step carries [AaDHAADH(P26L), AaDHAADH] as alternatives and the mutant's
    name, so the reverse direction (stated for the wild type) is also attributed to the P26L mutant.
  [nit] enzyme_alternatives / alternative_group have no reader in vision or clean_model: the drawing cannot say "or" yet
    (OQ-60).
  [nit] consolidate_reactions 1989: the report of the anchoring re-run inside the stage is dropped; participants it adds
    in round 2 are counted nowhere in output_stages (they are on the rows' completion records).

Answers to the orchestrator's seven points:
  (1) Hard gate holds. Every merged and removed row of the four replays checked against reference/<slug>.json by hand:
      biotin 4 merges = second copies of S2-S5, 2 transport merges = S6 copies; irinotecan 2 merges = copies of I1 and I3;
      urea 4 merges = copies of U1, U2, U3, U7 (+ the U4 transport copy), 1 removal "arginine => fumarate (ASL)" (not a
      reference step; U6 kept); artemisinin 1 merge = reverse of T10 (rev=True in the reference), 1 removal = lumped
      AD => AO (T5 and T6 both kept). No correct step removed.
  (2) Items 1-8 each have code and tests (inventory above); every merge/removal goes to quarantined_locked_reactions and
      final_payload_consolidation with quote; references rewritten except the via-list case; idempotent (replays and
      non_idempotent_stages []); fail-open (try/restore; test); offline-safe (network patched, cache puts 0).
  (3) OFF in code, ON only for 1/true/yes/on: confirmed (line 1180, tests 592-611). "Kit/server must set it": true, and
      neither does today. "Default-path failure no longer reproduces": false, see the first finding.
  (4) tests/test_oq_40_rhea_anchoring.py, 3 tests: each goes from two to three reactions with the same expected reason per
      reaction; none contradicts the brief, each is strictly stronger; the anchor code is unchanged in this diff (the only
      hunk in final_payload_reactions.py is appended after line 1152), so the edits cannot hide a regression. Authorized by
      the LEDGER hand-on, not the brief. Acceptable.
  (5) Mutants: 51 rows, 50 killed, 1 survivor (mutants-final-head.txt). The survivor item5b_removes_without_copy is
      equivalent: by_enzyme_record returns same=False whenever Y is None (line 1791) and the anchor path never sets Y None
      (1751). Harness applies one literal replacement to a git-archive copy and checks the old text occurs once. Sound.
  (6) Yes, confirmed on the kit outputs; caused by this stage when ON; follow-up allowed but it gates switch-on (second
      finding).
  (7) RESULT 11: Q1 option (b) reject (removal on an interpretation; and the pair is not even flagged today). Q2 yes, but
      only after the SBML follow-up and an equivalence expectation decision. Q3 OQ-50 / PO. Q4 acceptable as flagged (the
      paper places ARG2 in mitochondria of HSCs; removing it from the hepatocyte-cytosol step is defensible) but ARG2 then
      catalyses nothing: PO. Q5 an OQ-40 follow-up. Q6 = second finding, before switch-on. Q7 OQ-60. Q8 a real semantic
      risk (required co-catalysts without EC, e.g. CYB5/CPR with CYP71AV1, would read as "or"): PO ruling on the brief's
      rule. Q9-Q12 agreed.

Checked and found sound:
  Boundary: code in final_payload_reactions.py (appended only) and one registration line in final_payload_stages.py; new
    tests in tests/test_oq_41_consolidation.py; the OQ-40 test edit as above; no golden-seam file touched; no secret,
    cache or *quarantine_report.json in the diff.
  Cause: fixed by identity (same_molecule, Rhea anchor) and registry place, not by pathway or molecule names.
  My own replay of the four runs (worktree code, both modes) is byte-identical to the committed anchored/ and plain/
    *.steps.txt; idempotent true; second run merges/removes 0.
  Focused re-run on the worktree: test_oq_41 + test_oq_40, 125 passed.
  Stage forced ON in code: golden seams identical to the control run on the same scratch tree (35 passed; the 3 c011
    failures appear in both and come from the non-git scratch copy).
  Logs grepped: oq41-f1 165 passed; oq41-s3 SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 456 + 1 skipped,
    web 85, all EXIT 0, 0 survivors, clean STATUS on ac3ce46c (the stage OFF in all of them).

Not checked: live network behaviour of same_molecule from the stage; the nine older regression pathways; the drawings as
pictures (I read the kit's ON/OFF served.sbml and final_payload.json for artemisinin only); the live pre-freeze resolver
rollback path through prefreeze_with_final_fill with this stage (no test of it exists in this diff; the seam doc asks for one).
