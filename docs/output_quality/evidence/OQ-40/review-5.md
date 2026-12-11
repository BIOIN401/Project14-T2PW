VERDICT: APPROVE
Reviewed: oq/OQ-40-rhea-anchoring af6c32b0..eb669cdb (review-4 APPROVE head to round-5 head). c68b5a0d is tests only. cf1747eb and eb669cdb are docs and evidence only. `git diff af6c32b0 eb669cdb -- src` is empty, so the production code is still 484020c1's.

Findings (most severe first):

  [nit] tests/test_oq_40_rhea_anchoring.py:888-955 (the mol and memo tests): each recount line is now guarded against REMOVAL. Neither test guards against a recount that is applied only on the FIRST reuse, because each test has only two reactions.
    Failure scenario: I built two mutants on a git-archive export of eb669cdb.
      - once_memo adds `store[key] = (store[key][0], 0)` after :415.
      - once_mol adds `self._mols[key].gap = 0` after :389.
    The whole committed test file passes on both (55 passed). A scratch copy of the same two tests with a THIRD identical reaction (test_r5_thrice.py) passes on the head and fails on both mutants:
      - once_memo: reaction 3 is anchored to RHEA:14781 and gets ATP, CoA, AMP and diphosphate added, on an incomplete remembered judgement. This is the same wrong anchor the round-5 memo test guards for reaction 2.
      - once_mol: reaction 3 reads `no_fitting_record` instead of `candidates_incomplete`.
    This edit is a plausible "stop double-counting" change to a counter whose docstring says it counts again on every use.
    Fix: give the mol and memo tests a third identical reaction and assert all three are `candidates_incomplete`.
    A once-only FAMILY mutant (`self._fam[cid] = (fam, 0)` after :290) survived even my three-reaction variant (reactions named "pimelic acid", "Pimelate", "Heptanedioic acid"). I did not trace why: reaction 3 may meet the gap on another path. So I make no claim about it either way.
    Not blocking: the code is correct, and review 4's should-fix asked for removal guards, which are delivered.

Checked and found sound:
  Item 1, boundary and mechanics.
    - The delta touches only tests/test_oq_40_rhea_anchoring.py (100 lines appended after the last test, 0 lines changed or removed), docs/output_quality/results/OQ-40.md, and docs/output_quality/evidence/OQ-40/replay_r7/ (5 .log files, mutants.md, run.sh).
    - `git diff af6c32b0 eb669cdb -- src` is empty. No golden-seam file and no other existing test is touched, and no existing assertion changed.
    - The delta adds no cache, no `*quarantine_report.json`, and no secret (grep of the diff for key, password and DB host patterns: none). The commits are split tests / docs as the rules require.
    - The new helpers (_twice, _reasons, NoOls, _rival_joined_to_the_substrate_through_one_entry, _ran) shadow no earlier name in the file.
    - The worktree is clean at eb669cdb.
  Item 2, removal mutants. These are my own: a partial `git archive eb669cdb` export, one line deleted per copy, and `diff` against the head shows exactly that one line. I ran the whole file plus my scratch file through one queue job, oq40-r5b-all: one bounded, pinned pytest per tree, 0 survivors each.
    - Head export: 64 passed (61 committed + 3 scratch).
    - del_mol (:389): fails ONLY test_a_name_lookup_..._reuses_the_molecule among the committed tests.
    - del_memo (:415): fails ONLY test_a_gap_met_inside_a_remembered_match_....
    - del_fam (:290): fails ONLY test_a_gap_met_inside_a_remembered_family_....
    So each test fails because of its own line alone, and no other single-line removal trips it. This matches the worker's mutants.md, which I did not rely on.
  The fixtures are not tautological.
    - Both twin tests carry an in-test control: with ChEBI 999777 answered, both reactions are `several_fitting_records`. So the synthetic RHEA:99999 / CHEBI:999002 twin really is a rival that fits, and only the missing 999777 link changes the outcome.
    - Because del_memo and del_fam each trip only their own test, the memo test really reaches reaction 2 through the match memo (identical labels, so the key `(label, molid, name)` hits), and the family test really reaches it through `_Chebi._fam`. "Pimelate" is a synonym of the same row, so it has the same ChEBI id under a new memo key.
    - Neither test can pass "by accident" on the head: each outcome flips when its line is gone.
    - The mol test strips chebi_id and mapped_ids, and NoOls raises on S.OLS4, so the only gap is the name look-up remembered in Mol.gap.
  `+=` to `=` mutants. The suite catches all three, but not always by the line's own test:
    - eq_mol is caught by the round-4 test and the memo and family tests, NOT by the mol test.
    - eq_memo is caught by 5 tests.
    - eq_fam is caught ONLY by the mol test, not by the family test.
    The suite is sufficient. The pairing is incidental.
  Item 3, the urea shape. The RESULT doc says plainly that the family test builds the wrong-anchor effect and not the urea duplicate-citrulline row, and it cites review 4's real-data measurement (urea #16, 1 of 635 single-hide trials; review 4 also had 3 of 200 random trials). That is honest.
    It is an adequate guard. The duplicate row arises only because the step anchors when it should be `candidates_incomplete`, and that is exactly the decision the test pins. Removing the line is caught.
    I did not re-run rv4_gaps.py. With src byte-identical to the code review 4 measured (0 violations in 635 + 400 trials), a re-run cannot differ.
  Item 4, the RESULT doc.
    - Section 3e item 2 and section 15 now correctly say that each line is load-bearing on its own and that the round-4 "guard each other" claim was wrong. The irinotecan and urea consequences are as review 4 measured them.
    - The 3e item 4 reason is reworded and true. UrllibFetcher returns None only on HTTP 404 (http.py:54, :76-77). 429/5xx/network errors raise FetchError after retries, and other statuses raise at once. The live `_Budget` wrapper (final_payload.py:102-122) raises on refusal and never returns None. The one pedantic exception is a 200 whose JSON body is literally `null`.
    - Open question 17's added sentence and the new open questions 18 and 19 state review 4's two nits accurately. The round-5 tests paragraph says "Existing tests edited: none", which is true. Nothing else in the doc changed.
  Item 5, the focused run.
    - The independent runner's log oq40-h1.log: tree C:/t/oq/OQ-40 (HEAD eb669cdb, clean), 61 passed, BW_EXIT 0, 0 survivors.
    - My own head-export run: 64 passed, 61 committed + 3 scratch.
    - The worker's oq40-g1..g5 logs show the same per-mutant failures that I reproduced.

Not checked:
  Why the once-only family mutant survives a third reaction (see the nit).
  ruff on the test file: pytest collected and executed every new test without NameError on all 10 trees.
  SMOKE and the suites: the src is unchanged since review 4's oq40-s5 run, and the delta adds tests only.
  Rule slip: my first attempt queued ten separate queue.sh jobs. Each waits up to 60 min behind another session's research-platform container. I killed that driver tree by its own PIDs (taskkill //PID //T on my run_all.sh and on my waiter shell). It had not acquired the lock or started python. I re-ran everything as ONE queued job.
  My first queued run (run1-all.log) had a harness bug in my scratch file: it lacked the autouse fixture that turns the stage switch on, so the 3 scratch tests failed on every tree. Its results for the committed tests match the second run. Use run2-all.log.
  Scratch: C:/t/vis-runs/scratch/oq/review5-OQ-40/ (tree/ = partial git archive of eb669cdb; del_*, eq_*, once_* mutants; test_r5_thrice.py; inner_all.sh; run1-all.log, run2-all.log). Queue logs: C:/t/vis-runs/logs/oq/oq40-r5-all.log, oq40-r5b-all.log.
