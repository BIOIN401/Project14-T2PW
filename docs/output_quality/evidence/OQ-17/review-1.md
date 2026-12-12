VERDICT: APPROVE
Reviewed: oq/OQ-17-long-form c48ff1784fa90da6d5575c99b0aa9bcc07f9a67b..8197465684c7e3168a4012ef89c3373239ad818e (review 1, fresh)
Merge preview: d328b6d8 + 81974656 merges clean (integration only added the OQ-00a kit files, no overlap).

Findings (most severe first):
  1. [should-fix, doc] docs/output_quality/results/OQ-17.md:124 (and brief Required behaviour 5): "refused ... and the
     abbreviation's own hit kept (as before OQ-14)" understates the cost. A refused long form is treated as NO pair, so it
     also loses VIS-19's positive choice (`_apply_full_name` decisions `added` / `changed`, map_ids.py:7848-7861, e.g.
     "glucose (Glu)" -> 77), which predates OQ-14. Failure scenario (real PaperLexicon + `_paper_full_name`, run by me):
     "The pump moves one hydrogen ion (H+) across the membrane." gives base "hydrogen ion", tip "" (2 words > 1 letter), so
     a wrong or missing H+ hit can no longer be corrected by its name. Same for "nitric oxide radical (NO)" (3 > 2) and
     "advanced glycation end product (AGE)" (4 > 3). None occurs in the 29 papers; H+ normally maps on its own symbol, so
     the practical cost is small. Fix: say so in the RESULT doc / open question 5 so the PO rules on the real cost.
     PO option worth listing: a floor `words > max(letters, 2)` keeps "hydrogen ion (H+)" and still drops all 10 measured
     rows, Pi (4) and EV (3) (min letters among them is 2, words >= 3).
  2. [nit] tests/test_oq_17_long_form_word_count.py:115-121: `test_pi_to_1104_is_kept_when_the_full_name_is_empty` mirrors
     the caller with `if full else (result, {})`, so it reduces to `full == ""`; the id kept through `map_payload` is not
     shown with a mapped 1104 (the emulated DB ties Pi, base pid None). Disclosed in the RESULT doc; the `map_payload`
     test does prove no note is written and the result equals the no-text result.
  3. [nit, pre-existing, not this task] tests/test_compound_resolution_extraction.py: 3 failures (build_pwml_ir golden
     drift, e.g. PMC12312563 digest and PMC12444477 C_canned stop AMBIGUOUS_RENAME_TARGET). They fail identically with
     the base map_ids.py, so they are not caused by OQ-17. Someone should own them.
  4. [nit] Leftover worktree C:/t/oq/OQ-17-base (disclosed, RESULT:116); also my scratch worktrees under
     C:/t/vis-runs/scratch/oq/review-OQ-17/{merge,nofix} (see the end of this file).

Checked and found sound:
  - Diff: map_ids.py +6 (one `return ""` inside `_paper_full_name`, after the existing checks), new test file, and one
    hunk of test_oq_14_abbreviations.py. All inside the boundary. No golden-seam file, cache, .env or quarantine report.
  - The rule is general: it counts whitespace tokens of `full` vs `sum(ch.isalnum() for ch in name)`. No name, paper or
    pathway matching. Strict `>`. It only adds refusals (nothing newly accepted, also asserted by compare.py).
    One call site (map_ids.py:13013, compound rows); `name` is the stripped row name, keyed the same way as the pair's
    short form (spelling_key folds only NFKC, dashes and whitespace), so the two letter counts can only differ on NFKC
    compatibility characters. 6-word cap, clause filter, 4-letter check, deoxy refusal, `_apply_full_name` and OQ-15 untouched.
  - Adversarial run of the real function (script adversarial.py, base vs tip): unchanged and accepted: Glu (glucose /
    glutamic acid), cAMP (incl. 3',5'-cyclic), Ac-CoA (3<5), THF, DHAA, SN-38G, UDP-Glc (3<6), ATP, CoA, NAD+ (3=3),
    NADP+ (4=4), NADPH (4<5), FAD, FMN, NAADP (5=5), NaAD (4=4), NO, CO, CP, AA, SA, RA, PLP, SAM, GABA, α-KG, VLDL, FFA,
    Me, HMG-CoA, PAPS, ACP, TMAO, ROS. No Schwartz-Hearst pair at all for Pi ("inorganic phosphate"), PPi, SN-38, NADH,
    K+, CDP-ME, GSSG, Q. Why: Schwartz-Hearst keeps the shortest long form starting at the word the first letter begins,
    so a real name gets extra words only from trailing words that supply no letter ("ion", "radical"). Changed: only the
    Pi fragment and the three cases in finding 1.
  - Re-ran the worker's measure.py and compare.py myself (base map_ids vs merge tree): 29 papers, 142 pairs, 127 long forms,
    exactly 10 changed (GC-MS, BBA, TMS, AUC, MPPGL, EV, SCTR, i.e., PIAS, STATs), 117 unchanged, 0 name/key mismatches,
    0 extra drops with ASCII-only letters. Output identical byte for byte to long_forms_before_after.txt; TSVs identical.
    None of the 10 is a compound. Four study pathways: 0 compound full names change (biotin 3, irinotecan 0, urea 1, artemisinin 4 kept).
  - Edited test: only `test_known_cost_..._takes_a_correct_id_away`; the removed assertions (full == fragment, refused
    1104) encode exactly the old rule; the id-kept intent moved to the new file. Permitted by the brief.
  - Tests fail without the fix: tip tests with base map_ids.py (queue, rev17-nofix): 9 of the new tests and the edited
    OQ-14 test fail. Merge preview (queue, rev17-merge): oq_17, oq_14, vis19 (cofactors ATP/CoA/NADP+/NADPH unchanged),
    oq_15, c078, vis18, oq_00a, compound_resolution_extraction: 284 passed, 3 pre-existing failures (finding 3), 0 survivors.
  - Runner suite OQ-17-s1 log read: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 456+1 skipped, web 85, BW_EXIT=0.
  - Fatal ruff (E9,F63,F7,F82) clean on the three .py files.
  - RESULT doc matches the diff and the evidence, apart from finding 1.

Not checked: papers beyond the 29 under C:/t/vis-runs; the check kit (it replays final_mapped.json and cannot see a
Stage-2 change, as the RESULT doc says); the full suite on the merge preview (the runner ran it on the branch tip, and
integration only added independent kit files).

PO recommendation: take option (b). It removes the known cost (Pi -> 1104 refused by a clause fragment), drops only
non-names on real data (10 of 127), and keeps every cofactor name. Its own cost is small and limited to names with
letterless trailing words, mainly "hydrogen ion (H+)". If the PO wants that case too, the bounded variant is
`words > max(letters, 2)`, which measures the same on the 29 papers.

Scratch: C:/t/vis-runs/scratch/oq/review-OQ-17/ (adversarial.py, adv-*.out, meas-*.tsv, cmp.txt, rev17-*.log).
