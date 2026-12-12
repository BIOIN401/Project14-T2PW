VERDICT: APPROVE
Reviewed: oq/OQ-00c-kit-followups d91d4fdd..273c2590 (merge 75a735cd, parents d91d4fdd and 45356f7a; docs 273c2590). Integration tip at review time: df666139 (F5 merged after the branch's own merge).
Reviewer: fresh independent Opus reviewer, review 7. Probes and outputs: C:/t/vis-runs/scratch/oq/review7-OQ-00c/ (attr, mut, words7, prev, direct: .py, .txt, .json), all through bounded_run, 0 survivors each.

In one paragraph: the merge keeps every line of both sides, the two transporter tests now test something, and the hyphen rule is right. The merge preview against df666139 is clean, and on that merged tree the kit findings and the scores of the
four study pathways are the same as oq00c-h. The artemisinin disagreement is not from this branch: it entered integration with the OQ-20 merge e26813da, and OQ-50 is the open task that removes it. No blocking and no should-fix finding.

## Findings

Blocking: none. Should-fix: none.

Nits (none needs a round before the merge):

  [N1] output_checks.py:471 `transporter_marked` is now redundant, and it is per species while the "modifiers" tuple is per reference. With `_is_catalyst_ref` reading only the sboTerm, the four transporter tests all pass, because integration's
    rewrite already carries the mark. Failure scenario: a transport that holds the same species twice, once marked and once as a plain SBO:0000020 reference: the second is read as the transporter too and nothing is reported (run in `mut.txt`).
    Today's exporter writes no regulator on a transport (sbml.py:1051), so this cannot happen on our own files. The simpler resolution is integration's tuple alone, with `transporter_marked` and the `marked` argument removed.
    The comment in `_is_catalyst_ref` ("what a transport's transporter carries on integration today") and the one at tests/test_oq_00c_output_checks.py:503 ("SBO:0000013 on the transport's modifier reference") are out of date.
  [N2] output_checks.py:1249, 1251: the hyphen forms know only the ASCII hyphen. "de-activates" written with U+2010, U+2011 or an en dash, as publishers print it, and "de activates" are read as activation, as in every earlier version. 0 of the 101 saved words is one.
  [N3] RESULT 15.6, artemisinin: "11 catalyst findings and 8 molecule findings". The new findings are 11 catalyst and 6 molecule errors plus 2 info lines. The whole set holds 15 catalyst findings.
    Also "the cause is on the exporter side of integration, not verified" and "Needs a task": both are answered under (d). The branch's note that the `model_vs_drawing` warnings left because of integration is right.

Already reported by review 6 and unchanged: the bare `down` (P1), negated phrases (P2, N3), and the word lists outside the boundary (RESULT 15.5 items 1 to 8).

## (a) The merge

- Re-done with `git merge-tree` on the two parents: one conflict, the "modifiers" lines of `sbml_facts`. The committed merge differs from the automatic merge in two files only: output_checks.py (the conflict and the S1 lines) and
  tests/test_oq_00c_output_checks.py (M2 and S1 rows). Nothing else was touched by hand.
- Against 45356f7a, `src` differs only in this branch's own two files (output_checks.py, layout_metrics.py). Against d91d4fdd, output_checks.py gains exactly the OQ-70b code: `_link_effect`, `_SBO_EFFECT`, `_link_modifiers`, `_drawn_links`,
  the link-modifier block and the moved `eff` / `drawn_int`. Both sides of the conflict are kept.
- The worker's KeyError claim is true, by execution: with integration's line alone all four transporter tests raise `KeyError: 'transporter_marked'`. With the branch's line alone all four pass. My own resolution (N1) passes all four as well.
  `_sbml_steps` is the only reader of `sbml_facts()["modifiers"]`.

## (b) The tests

- The old assertion was stale: the exporter writes SBO:0000019 plus `<t2pw:transporter/>`, so the old replace changed nothing (printed, block unchanged, 0 findings). The new `_as("SBO:0000019", False)` removes the mark and gives the two expected findings
  ("a transporter in the drawing but a regulator in the SBML", and the reverse). Same intent, same shape of assertion.
- Breaking the checker: "every modifier is a transporter" fails the plain-modifier test only; "no modifier is a transporter" fails the other three; "only the mark counts" fails the new SBO:0000013 test only. Each test guards its own rule.
- `_as` cannot pass without testing: if the exporter's form changes so that the edit does nothing, the plain-modifier test fails.

## (c) `_effect`

- As asked: "autoinactivation", "de-activates", "inactivates", "deactivates", "peptide-repressed" are inhibition; "calmodulin-activated", "disinhibits", "derepresses", "reactivates" are activation. "auto-inactivation", "auto-de-activates" and "cis-inhibits" are right too.
- Saved data, 1382 files, 101 distinct words: 97ce3125 to head changes one word ("inactivates", activation to inhibition, 4 uses, all in PMC11405693); e7eaf0c0 to head changes none.

## (d) f10 and the kit

- f10 log: 2004 lines, same bytes as the copy in logs/oq, HEAD 75a735cd, empty status, five cleanup reports with 0 survivors, BW_EXIT=0. The "new" run holds 00a, 00c, OQ-60, 61, 70, **70b**, clean_model_sbml, vis30 and vis31: 331 passed. Vision 461 passed,
  1 skipped. Ruff clean. The 60 and 25 failures are the runs on old code, as intended.
- The committed checks.json and score.json of oq00c-h equal the live output on all four pathways. My own run of the checks on the branch reproduces them (findings, score, SBML and auto drawing).
- irinotecan 39 -> 35: from OQ-70b. Integration alone has 39 at edd859a2 (oq50-int5) and the OQ-70b head has 35 (oq-70b2).
- **artemisinin 65 -> 65: from integration alone, not from this branch.**
  - Saved runs of integration alone: oq-int0 (C:/t/oq/int at a19c3fc3) has the same 65 `drawing_vs_sbml` findings as oq00c-h, text for text. oq50-int5 (edd859a2) and oq-70b2 (a0ab5d35, whose `src` equals 45356f7a) show the same place pattern.
  - final_payload.json, served.sbml and all four SVGs of oq-70b2 and oq00c-h are byte-identical on all four pathways. This branch changes no deliverable.
  - Origin: the same saved payload through ddfcc8f8 gives "ADS complex ... unspecified location"; through the next merge e26813da (OQ-20, a wrapper complex is written as its protein) it gives "ADS ... cell", "FPS ... cytoplasm", 65 both times (`dvs-ddf.txt`, `dvs-e26.txt`).
    The disagreement itself is older than OQ-20 (the SBML said "unspecified location"); OQ-20 changed its wording because the SBML now uses the protein row's own place. The drawing was in 'glandular trichomes' in both.
  - It shows on this branch only since it merged integration: oq00c-g was built on 15316a65, before OQ-20.
  - Owner: OQ-50. Its kit runs oq50-head5, oq50-head7 and r5-artemisinin have 0 `drawing_vs_sbml` findings on artemisinin. No new task is needed.

## (e) Merge preview against df666139

- `git merge-tree --write-tree 273c2590 df666139`: exit 0, no conflict, tree 34f7c89c. It adds only F5's files to the branch.
- F5 changes the SBML (`t2pw:noDatabaseId`) and the drawing (the "!" mark), both read by this checker, so I ran the merged tree too. Findings and scores equal oq00c-h on all four: 65, 9, 35, 23 errors, none gone, none new. The F5 flags are there (12, 8, 20, 50 in the SBML).
- Tests called as functions on that tree: 00a 70, 00c 91, OQ-70 30, OQ-70b 19, F5 8, OQ-60 20, 0 failed (19 tests of 00a need fixtures and did not run).
- The branch can be merged by the main orchestrator. Compared with integration alone, the checker then reports fewer false errors (artemisinin 74 -> 65, biotin 15 -> 9, urea 30 -> 23, the round 5 wrapper rule of review 5) and three more true ones on urea (the same Rhea record twice in one place).

## (f) Boundary and hygiene

- Outside the evidence folder the branch differs from 45356f7a in six files: output_checks.py, layout_metrics.py, the 00a and 00c tests, and the two RESULT docs. No golden-seam file, cache, .env, settings or quarantine report of its own (the count of tracked quarantine reports is 86 on the branch and on integration).
  `OQ-18/chebi_cache.json` in the merge is integration's own evidence file. Round 8 evidence is 0.24 MB. Worktree clean.
- RESULT 15.5 and 15.6 match the diff, name the edited tests with old and new assertion, and say what was not run. Exceptions: N3.

## Not checked

- pytest on the preview tree (pinned_pytest needs a checkout), SMOKE, the golden-seam suites and the vision chunk with F5 in. They belong to the merge.
- The real kit on the preview tree: I used the saved stage output of oq00c-h, so the output stages did not run again, and I compared no PNG and no layout numbers.
- The e7eaf0c0 and earlier code, approved by reviews 5 and 6, beyond what the merge touches.

## Rule slips

- Implementer: OQ-00c-f10.sh holds `rm -rf` on its own scratch folders, as the earlier scripts did.
- Mine: several commands per Bash call. One heredoc into `cat` made an empty scratch file, which I removed at once (no heredoc into python). My light probes ran one at a time while OQ-18b-rp1 held the heavy lock; I queued nothing. OQ50-WANTS-LOCK was absent at both checks.
  Scratch exports of three trees stay in the review folder. Nothing in the worktree changed except this file.
