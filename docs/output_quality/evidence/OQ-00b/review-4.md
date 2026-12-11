VERDICT: APPROVE
Reviewed: oq/OQ-00b-reference 4fd4b5a8..f46bd98d (fix round 3). Reviewer: Sonnet, fresh read-only; nothing in the worktree was modified except this file. Paths relative to docs/output_quality/.

Summary: all five review-3 items are closed as claimed. The delta touches only reference/{biotin,irinotecan,urea_cycle}.json, results/OQ-00b.md and the two check outputs. No blocking finding; two nits.

Findings (most severe first):
  [nit] results/OQ-00b.md sec.5 item 12: the stated reason for the ten tier-less urea entries ("quote says enhance, inhibit or upregulate without naming a mechanism, so no tier is entered rather than a guessed one") does not hold as a rule. 37 tiered entries are also plain "upregulate" statements, and the HIF-1a->NOS quote ("mTORC1 hyperactivation stabilizes HIF-1a, promoting iNOS") does name a mechanism. Failure scenario: a reader trusts the sentence as the rule and wrongly predicts which entries carry a tier. Harmless to scoring because `tier` is optional (urea `notes`: "`tier` is an optional key naming the branch") and the check accepts its absence. Fix: reword to "the ten without it are left unassigned; `tier` is optional", or add tiers (IL-13, PPARg/d agonists, galectin-12 -> "transcriptional"; HIF-1a, TLR4 -> "transcriptional"; ammonia/arginine -> "polyamine branch"/"arginine branch" as the writer sees fit).
  [nit] Aliases "UDP-Glucuronosyltransferase" (irinotecan), "argininosuccinate synthetase 1" (urea ASS1), "carbamoyl phosphate synthase 1" (urea CPS1) occur only in reference-list titles (irinotecan n=2, urea n=1 each). They denote the right proteins in those titles (UGT isoforms; endothelial ASS1; the CPS1 promoter), so they are correct, but they add nothing for scoring the paper body. This is the same class RESULT sec.4b already declares for reference-title spellings. No action needed.

=== 1. Biotin ATP (verified by my own load of the JSON and the paper text) ===
- molecules[ATP] has `from_rhea_only: true`; the mentioned_not_placed "ATP" entry is gone. Paper text (biotin/.../PMC12642757/01_source_text.txt): the only ATP statement is the energy cost "at least six enzymes and 19-20 molecules of ATP equivalents ... to produce one molecule of biotin"; no step participant. Restoring the flag is right, and the same-file `not_stated` and S5 notes stay consistent with it.
- CHEBI:30616 is in the complete block of S1 and S4 (counted in the steps: S1 1, S4 1, others 0); orphan check passes.
- Counts by my own count: biotin mentioned 10 (list printed: BioX, YigM/BioP, ECF T, ECF A, BioC, BioH, BioZ, BioI, acetyl-CoA carboxylase, pyruvate carboxylase), flagged 16 of 23 molecules. Urea mentioned 10, flagged 13. Irinotecan mentioned 12, flagged 8. Artemisinin mentioned 7 (check output). RESULT sec.1 table and sec.4b match.

=== 2. Urea `notes` rule sentence ===
"A signal and its named mediators are both entered when the sentence names both (glucagon with HNF1 and NF-Y; cAMP with Sp1 and CREB; glucocorticoids with PGC-1a and FoxO)". Accurate: the file holds glucagon/glucocorticoids/cAMP -> NAGS with HNF1/NF-Y and Sp1/CREB, and glucocorticoids -> ASL with PGC-1a/FoxO, as the review-3 sentences showed. The sentence is internally consistent with the following "Not entered" list.

=== 3. Tier count ===
60 regulation entries, 50 with `tier`, the ten without are exactly those named in RESULT item 12 (IL-13, PPARg agonists, PPARd agonists, galectin-12 -> ARG1; HIF-1a, TLR4 -> NOS; ammonia and arginine -> ARG2 and ODC1). Count and names correct. Leaving them tier-less is sound: `tier` is declared optional in `notes` and RESULT sec.3, and no checker or documented consumer requires it. Only the rationale sentence is loose (nit above).

=== 4. Aliases ===
Each occurs in its paper (see nit) and denotes the named protein: "UDP-Glucuronosyltransferase gene/isoforms" (UGT1A1, UGT1A9 are UGT isoforms; the alias is listed under both, like the existing family spellings); "Endothelial argininosuccinate synthetase 1" = ASS1; "carbamoyl phosphate synthase 1 promoter ... liver cells" = CPS1. Alias totals 43/64/88/28 match the check output.

=== 5. Alias check wording ===
RESULT sec.3 now says occurrence, not denotation. Honest and sufficient; the script is unchanged (rule 10 still proves a whole token occurs), which the wording now states.

=== 6. Nothing else changed ===
git diff --name-only: the 6 files above only; all in reference/, results/, evidence/OQ-00b/. In the JSON diffs only biotin ATP (flag restored, mentioned entry removed), the two irinotecan alias lists and the urea ASS1/CPS1 aliases plus `notes` changed; no step, complete block or equation hunk. RESULT hunks end at line ~121; section 9 (line 159 on, the four PO questions) has no hunk. No cache, .env or quarantine_report.json; no golden-seam file. `git status --porcelain` clean before and after my runs.

=== 7. Scripts, run by me (bounded_run.py, labels rv00b-4check_reference and rv00b-4check_reference_negative, --timeout 300, python -I, script files) ===
- check_reference.py: exit 0, FINAL SURVIVING COUNT 0, PASS. mentioned 10/12/10/7; proteins 17/15/44/11; aliases 43/64/88/28; regulation 2/5/60/0; steps 7/8/18/10.
- check_reference_negative.py: exit 0, surviving 0, "26 of 26 injected defects caught".
- No heavy-lock queue used (job about 0.4 s each, as in earlier rounds).

Checked and found sound: biotin ATP restoration; counts; urea rule sentence; 50/60 tier count and names; three aliases; scope of the diff; both scripts reproduced.
Not checked: further omitted regulators in the urea paper (not in this delta); Rhea, ChEBI and UniProt were not re-fetched (no complete block changed); whether every other reference-title alias in the earlier rounds denotes its protein.
