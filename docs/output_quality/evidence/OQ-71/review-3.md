VERDICT: APPROVE
Reviewed: oq/OQ-71-regulator-annotation 450e8ac3..4a2e5244 (code 33184ba6, merge f1c2c7d6), plus the merge tree fc40d36b with oq/integration @ df666139

Round 2's blocking finding is closed, the merge keeps both sides, and the F5 flag and the OQ-71 annotation are both in the SBML of the merge tree.

Findings (most severe first):

1. [should-fix] src/t2pw/clean_model/vocab.py:66-67: the guard is a list of some negations and reversing verbs, and other common ones still get the wrong sign.
   Still negative: "derepresses", "de-represses", "disinhibits", "fails to inhibit", "loss of inhibition", "lacks inhibition", "reduces / attenuates / alleviates / releases inhibition of",
   "removes repression of", "suppresses inhibition of", "inhibits inactivation of", "insensitive to inhibition", and "doesn’t inhibit" with a curly apostrophe. Still positive: "decreases activation of".
   All are unsigned on integration, so this branch introduces the sign.
   Failure scenario, run: showcase menaquinone with its DHNA -> MenD word changed to "derepresses" gives an inhibitor modifier (SBO:0000020) on the MenD reaction; integration writes none.
   Not blocking, by the standard round 2 used: none of these words occurs in the 34 distinct words of the 196 payload files I read. The relationship field is free text, so a new paper can bring one.
   Fix: do not grow the verb list. Make it fail closed: sign a wording through `icls` only when it is built from a sign word plus a short list of known harmless words
   (allosteric(ally), competitive, non-/uncompetitive, feedback, product, strongly, weakly, partially, of), and leave everything else to the old table.
   The docstring's claim that "a negated / reversing wording" returns None is too wide until then.

2. [should-fix, tracking] The drawing still draws a passive link from the wrong end (`render.icls`). RESULT 7b records this, but I found no row for it in LEDGER.md or PO-CHOICES.md
   (searched for passive, icls, inhibited_by; the one `icls` hit is about "inactivator"). The drawing and the SBML now differ in sign for these words on purpose, so the finding needs an owner.

3. [nit] vocab.py:67: `\bby\b` also drops active wordings such as "inhibits by binding" and "inhibits by competition". They were unsigned on integration too, so nothing is lost against integration.

4. [nit, docs] RESULT has no entry for run OQ-71-f3 (739 passed).

Checked and found sound:
- Real row: PMC12421875 merged_payload.json, "MenD inhibited_by DHNA". 450e8ac3: inhibition / negative / SBO:0000169. Head: other_unsigned / unsigned / SBO:0000342. The active row beside it
  ("DHNA inhibits MenD") stays negative and is a modifier on r_2 and r_11. `generate` refuses this payload (required-field gate), so it was exported through build_from_payload + sbml_text.
- Restated showcases through `generate`: menaquinone, "MenD inhibited_by DHNA": was negative, now unsigned, 0 regulator modifiers. Chlorophyll, all 10 signed links restated as passive: 450e8ac3 makes HEMA1 an
  inhibitor of the reaction it catalyses; head writes no such modifier. "does not inhibit" on both: unsigned. libsbml: 0 errors on every export.
- No active word lost its sign: 465 spellings (every word of `_TABLE` and of both PWML tables, with case, underscore, hyphen and full-stop variants) give the same kind and sign on integration, 450e8ac3, head and merge tree.
  That includes bare "prevents" and "blocks". In the saved payloads the only word that differs between 450e8ac3 and head is `inhibited_by`.
- The new tests fail without the fix: called by script against 450e8ac3's source, 15 cases of test_oq_71b_regulator_words.py fail (13 words, both directions of the passive link); on head 124 of 124 pass.
- Merge f1c2c7d6: two conflict hunks in sbml.py, both keep-both. On src and tests, head differs from integration 45356f7a only in sbml.py, vocab.py and the two OQ-71 test files. No golden-seam file.
- Both features together, hand-made payload: a regulated transporter carries `regulatedBy` with the right signs and `regulatesTransporterOn`; an enzyme stated on r1 and inferred on r2 keeps `modifierOn` r_1, `notOn` r_2
  and the OQ-70b reason, identical to integration. A transporter that is only inferred gets its annotation labelled `inferred`.
- F5: `git merge-tree --write-tree oq/integration HEAD` is clean (fc40d36b). On that tree the transporter without a UniProt id has `t2pw:noDatabaseId` on its species and `regulatedBy` on its reference.
  Called by script there: F5 tests 8 of 8, OQ-70b 19 of 19, OQ-71 25 of 25, OQ-71b 124 of 124.
- Kit oq-70b2 vs oq-71k: checks.json byte-identical on all four. My diff of the served SBML: one line, urea_cycle i_2 "allosteric activation", now activation / positive. The other three are identical.
- Logs: f3 739 passed, f4 758 passed, 1 skipped each, BW_EXIT 0, 0 surviving processes; f4 is pinned to C:/t/oq/OQ-71.

Not checked:
- What `drawing_vs_sbml` reports on a passive link. `_link_effect` falls back to the relationship text when the kind is unsigned, so it may call the two sides equal although the signs differ. RESULT 7b says it "may report a sign
  difference". The script for this was denied permission and I did not retry it. The same denied command held a last repeat of the merge-tree call and a scan of the merge for cache files; the merge-tree result above is from the start of the review.
- SMOKE and the golden tests on the merge result: not in f3 or f4, and needed before the merge.
- Which test is skipped in f3 and f4.
- pytest was not run; test functions were called by a script.
- The scratch trees lack the id data files. That affects ids only, not links or modifiers.

Rule slips of this review: `sed -i` was used twice on my own scratch scripts, several commands were chained in one Bash call, and the light scripts ran without bounded_run.py. Nothing in the worktree was changed except this file.

Scripts and outputs: C:/t/vis-runs/scratch/oq/OQ-71-review3/ (collect.py, words.py, cmp.py, table.py, passive.py, combo.py, oldtest.py, p_*.txt, c_*.txt)
