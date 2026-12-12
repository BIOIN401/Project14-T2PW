VERDICT: APPROVE (merge with the stage OFF in code, as it is). One should-fix is a gate before `T2PW_CONSOLIDATION` is set ON anywhere.
Reviewed: oq/OQ-41-consolidation 7a6e2111..9c14489d (round 6: c97fd7f7, 2b431fc9; merge 6eeb20bf; docs 9c14489d)
Reviewer: independent delta review 4 (Opus), 2026-12-12.
Scratch evidence: C:/t/vis-runs/scratch/oq/review4-OQ-41/ (r4.py/.txt, r4-m43.txt, r4-mint.txt, scan.txt, scan2.txt); queue log C:/t/vis-runs/logs/oq/rv41r4.log.

Findings (R = src/t2pw/service/final_payload_reactions.py):

  [should-fix, gate before the stage is ON] 1. R:1729 (`return field`) with R:1756-1765: two stated directions, a bare `reversible: true` (or direction "<>") on one copy, and
    no quote or paper sentence that says reversible. The two steps become one, and the second stated direction leaves the SBML. Run on this head:
      OFF: SBML has "A to B" and "B to A".   Drawing: both steps.
      ON:  SBML has only "A to B", reversible="false", directionStated=false ("the paper did not state a direction").   Drawing: one step drawn "<>".
    So the worker's choice does lose something stated (both quotes stay in `evidence_quotes`, the step B to A does not), the drawing and the SBML disagree, and brief item 8
    says the opposite: one reversible step only if the paper states it, otherwise both stay and are flagged. The result is the same when the paper text says "irreversible".
    OQ-43 does not repair it: on the trial merge with oq/OQ-43-reaction-keys the output is identical, because its open rule is "no quote, not stated".
    Why it does not block this merge: the stage is OFF; the old code did the same; and nothing produces a bare flag today. I read 605 real payload files (8043 reaction rows):
    7 rows are reversible, all 7 written by this stage from a real quote. The RAG row writer (rag/synthesize.py:1624) emits no such field, and the OQ-30 cleaner keeps the
    flag only beside its quote. Only a hand-made or edited payload reaches it.
    Fix, about two lines: in `resolve_pair`, work out the quote first and merge only when there is one; otherwise fall through to the existing "both kept, flagged" branch.
    Then change the last case of `test_reversible_evidence_from_the_paper_text_is_the_sentence_and_a_bare_direction_field_has_none` (tests/test_oq_41_alternatives.py:224-227)
    to: two rows, both flagged, two reactions in the SBML.

  [nit, docs] 2. RESULT section 16, finding 2 says the other option was not taken, but not what that costs (the lost direction above). Add it with the fix.
  [nit, by reading only] 3. R:1686: `a.get("alternative_to") or others` keeps the first list if a step is merged a second time and gains one more enzyme of the class, so a named enzyme's
    SBML `to` can miss the later partner. The drawing group is right. Nothing wrong is added; a partner can be missing.
  Review 3 nits 4 to 7 are still open, as the RESULT says. Nit 8 is fixed.

(a) Blocking finding of review 3: CLOSED. Five cases run, in the row, the report, the SBML and the drawing model:
  CYP71AV1 + CPR named, CYP76 unnamed: `alternative_to` = CYP71AV1 only, in the row, the report and the SBML `to`; CPR has no mark and no group; drawing group 0 = CYP71AV1, CYP76.
  The same when CPR has no EC, and when CPR is unnamed too. Two named classes with one unnamed enzyme each: each is paired only with its own class, two groups in the drawing.
  ARG2 ruling: still met. Arginase-1 and ARG2 are one "or" group in the drawing, both are modifiers in the SBML, each naming the other; a second run changes nothing.
  The test fails on the old code with exactly the reported defect (['CYP71AV1', 'CPR']), r6/old-code-7a6e2111.log.
(b) Search: CLOSED as asked. Bare flag plus paper sentence: one step, the sentence as `reversible_evidence`, SBML reversible="true" with the quote, drawing "<>". Bare flag on one copy and
  the evidence field on the other: the quote is carried. No quote anywhere: no `reversible_evidence` is written, nothing is invented, the SBML says not stated. The remaining loss is finding 1.
(c) Docs: section 0 item 3 and lines 130, 164, 262 are marked superseded; section 16 matches the diff and says what was not run.

Checked and found sound:
  Merge: `git merge-tree --write-tree HEAD` is clean against oq/integration (df666139) and against oq/OQ-43-reaction-keys. My scenarios give identical output on both trial trees.
    Against 45356f7a the branch changes only the stage, its registration and the 20 lines of `_mark_alternative` in sbml.py, so the OQ-70/70b code came through whole.
  Tests: my queue job on HEAD 9c14489d: 160 passed (alternatives, consolidation, OQ-60, OQ-70, OQ-70b). The same files plus F5 and VIS-30 on the trial merge with df666139: 178 passed, 1 failed.
    The failure is my scratch copy, not the code: it holds only src and tests, and the test needs the `reference/` folder ("no reference PWML under ..."). 0 survivors.
    Worker's log r6/head-2b431fc9.log: 270 passed on a clean tree.
  Suites of 7a6e2111: the round-6 code sits inside the stage, which is OFF in every suite, and `_mark_alternative` returns at once on a payload without marks, so the round-6 code cannot change
    them. The OQ-70 half of the delta is new to this branch since that suite run, so the usual post-merge SMOKE is still needed (gate 4); I found no reason for it to fail.
  No golden-seam file, cache, secret or quarantine report in the delta.

Other gates before ON, unchanged from review 3: OQ-72 (two arrowheads) and the product owner's decision on the recorded-payload equivalence test.

Not checked: SMOKE, golden, vision and web suites on this head or on the merge; the kit and the four study pathways with round-6 code (review 3 found that none of them hits either changed case);
  a rendered picture (I read the drawing model, not a PNG); live runs; the trial merge of HEAD, df666139 and OQ-43 all three together.
