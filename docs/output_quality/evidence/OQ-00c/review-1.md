VERDICT: CHANGES
Reviewed: oq/OQ-00c-kit-followups 15316a65..991c9b57 (code head b38ab64f; `git diff b38ab64f..HEAD --stat -- src tests` is empty)
Reviewer: fresh independent Opus reviewer, review 1. Read RULES.md, briefs/REVIEW.md, the OQ-00c brief, the whole code diff, the kit diff, then the RESULT last.

Findings (most severe first):

  [blocking] src/t2pw/vision/checks/output_checks.py:1470-1472 with 1461 and 1478/1513: the new "one payload step answers several
    reference steps" rule (the generalisation of lumped_group) registers a payload step as answering every reference step it is a
    CANDIDATE for, and candidates include the loose "record's own sides on a non-currency molecule" match (line 1461). Two reference steps
    whose Rhea records share a non-currency cofactor pair then make each other's molecules "expected" on both payload steps, so a real
    wrong addition is never reported. Failure scenario, reproduced on real data (reviewer probe
    C:/t/vis-runs/scratch/oq/review-OQ-00c/probe_mask.py, bounded_run rv00c-mask, 0 survivors): urea payload of oq00c-a, merged
    reference. Payload #18 "spermidine synthase reaction" answers A4 and A5 through dcSAM -> MTA (both records). Add 'spermine' (A5's
    product) to #18's outputs: `wrongly_added` stays [('U2', '#1 CPS1 reaction', 'AMP')] (unchanged), `added_wrong` of #18 is [] for A4
    and A5, tier-1 wrong []; A4 only drops equals -> partial ("adds some of the right ones", which is false). Control: adding 'urea'
    instead is reported for A4 and A5. On the OQ-00a code (lumped_group only) spermine on #18 was a wrong addition. This is exactly the
    defect the kit must catch once anchoring (OQ-40/41) adds participants from a mis-chosen sibling record. The brief's addition asked for
    a lumped_group decision, not a wider rule. Bounded fix: build `answers` only from candidates found through the stated/implied sides
    (`a & s_in and b & s_out`) and from the enzyme-plus-molecule rule (line 1473-1475), not through the record-cofactor match; add a test
    with two reference steps whose records share a non-currency cofactor pair (A4/A5 shape) asserting the sibling's product on the first
    payload step is in `wrongly_added`, and keep test_r5_one_payload_step... green (it goes through the enzyme rule).

  [should-fix] docs/output_quality/results/OQ-00c.md:176 (open question 1) with output_checks.py:1039: the anchored `unbalanced_step`
    error compares payload formulas (enrichment, i.e. neutral PubChem forms; `_formula` prefers `enrichment.compound.formula`) with Rhea
    coefficients (charged major microspecies plus explicit H+). The RESULT names the protonation false positive only under option (b), but
    its own probe (probe_unbal2.txt, "as run, formulas injected") got the H +1 error from the REAL enrichment formula of 'ammonia' (NH3)
    against the record's NH4+, and recommends (c) "then (a)'s check unchanged". Under (c) an added H+ gets ChEBI formula "H" (passes the
    `_formula` regex, unlike PubChem "H+"), while paper rows keep neutral formulas: mixed protonation states, and a balanced anchored step
    reads as an error. Failure scenario: urea CPS1 #7 (RHEA:18029) with formulas present reads error {"H": 1} although the record is
    balanced. Fix: state this cost under (a) and (c) honestly, and either make an H-only difference on an anchored step (record `balance`
    "balanced") an info/warning, or open it as a product question. Latent today: 0 anchored steps have a formula on every participant.

  [nit] output_checks.py:866-878: the by-anchor duplicate is reported in addition to the in/out duplicate for the same pair, so each of
    the three urea duplicates (NAGS #0/#6, OTC #2/#8, ARG1 #5/#10) is counted as two errors; summary column 5 urea 3 -> 8 counts the same
    three defects twice. The brief asked to keep both checks; consider one finding per pair (or note it in the README column text).
  [nit] output_checks.py:417 with 510: `transporter_marked` is a set of species ids per reaction, so if one species were ever written on
    one transport both as a marked transporter and as a plain SBO:0000019 regulator, the regulator reference would read as a transporter.
    OQ-70 writes no regulator on a transport today, so no current failure.
  [nit] output_checks.py:383-387: a place fragment that contains a reference step id as a word is dropped as "not a place" (e.g. a real
    place "S1 segment" when a step is S1). Named under reference_problems, so not silent.

Checked and found sound:
  - Boundary: changed files are output_checks.py, tests/test_oq_00a_output_checks.py (one test), tests/test_oq_00c_output_checks.py (new),
    docs (RESULT, OQ-00a corrections the brief ordered, evidence). No golden-seam file, no cache, no .env, no *quarantine_report.json.
  - Edited existing test: only test_score_carries_the_provisional_label -> test_score_carries_no_provisional_label; listed in RESULT s.4
    with old and new assertion; the brief orders exactly this edit.
  - (A) list-valued target_step (union of step enzymes, stated+implied, with aka), list/null/string stated.place (_place_texts), implied,
    complete_parts (used-minus-made union, intermediates neutral), proteins[].aka (folded keys, digit-only skipped), new keys in _REF_KEYS,
    unknown keys still named. Read in code; tests a_* fail on 15316a65 (f4 log, TypeError for list target_step) and pass on b38ab64f.
  - Findings 1-6 and 8 each have code and a test that fails on the old code (f4 log: 27 failed / 3 passed; the 3 are the two (guard)
    transporter tests and the lumped_group test, which the old code already handled). Finding 7: verified at tests line 785.
  - Finding 2 on real data: urea A6 reads missing with three ARG1 candidates under `rejected` (enzyme Arginase-1 vs ARG2; place cytosol
    vs mitochondria). Biotin S7 reads missing and that is true: every biotin payload transport is an import (extracellular -> intracellular).
  - (C) duplicate by anchor: same completion.rhea_id + same place key, error for rhea, warning for rhea_generic; unbalanced with
    record coefficients via payload_name or slot/name_at_anchoring (stage's own current_name), side input/output = drawing left/right
    (drawing_model maps left=inputs, right=outputs); both TODOs removed. The three urea by-anchor errors are true duplicates (identical
    participants, same place; checked in checks.json).
  - Transporter encodings: SBO:0000013, or any modifier reference holding a `transporter` element (OQ-70 writes SBO:0000019 plus
    t2pw:transporter, read on branch oq/OQ-70-sbml sbml.py/sbo.py); plain SBO:0000019 stays a regulator; no SBO:0000284 in code, tests or
    any served.sbml of the runs. test_e_oq70 is not vacuous (it fails on old code with "transporter ... is a regulator in the SBML").
  - (D) SCORE_PROVISIONAL and the `provisional` key gone; absent from all four oq00c-a/c score.json; removed from kit summary, README.
  - Kit: OQ_RHEA_ANCHORING=0 switch, fixed today 2026-12-01, Cache(folder=C:/t/vis-runs/oqkit/rhea_cache), no fetcher; cache copy is 635
    files and identical to the OQ-40 cache (diff -rq clean); evidence oqkit copy identical (diff -rq: only rhea_cache). Summary column 6
    is errors / info (n() defaults to sev="error").
  - Real-data numbers: stages 54 reactions, 17 specific, 1 generic, 36 not anchored, 45 added (summary.md of oq00c-a). Score totals in
    RESULT s.6.2 match every score.json of oq-base16 and oq00c-a. Reference sha256 in HEAD.txt c4bf165c / c9e5ed1b / 08e3212b / d60e1346.
  - Determinism: a vs b sha256-identical on checks, score, served.sbml, final_payload, stages, drawing (all four); a vs c identical except
    score.json `git_head` (diffed). Evidence copies byte-identical to C:/t/vis-runs/out/oq (cmp on every file).
  - No check that passed before now fails: oq00c-int-oldref (integration code) vs oq00c-off (this code, anchoring off) differ only in the
    unbalanced_step info text "(not anchored; ...)"; severity counts identical on all four. Every move off -> a is in RESULT s.6.5 with
    a cause (artemisinin +8 drawing_vs_sbml from unplaced DB-added participants, urea spine selfcheck +3, biotin BioB duplicate hidden).
  - Focused run f4 on clean b38ab64f: 119 passed, 00c vs old code 27 failed / 3 passed, vision 456 passed 1 skipped, ruff clean,
    FINAL SURVIVING COUNT 0 (read in C:/t/vis-runs/logs/oq/OQ-00c-f4.log).
  - Open questions 2-8 are honest; 3 and 5 are real defects found by the kit and correctly not fixed here.

Not checked:
  - The "no Rhea lookup answered" line on a pathway with no cache entries: none of the four is such a pathway; read in code only.
  - I did not run the test suites myself (code unchanged since f4, verified by empty diff); one reviewer probe only, under bounded_run.
  - The t70 runs' scratch trees (src exports of oq/OQ-70-sbml 65d3740b) were not re-derived; I read the OQ-70 exporter on its branch.
  - Rule note: REVIEW.md says the reviewer does not commit; the dispatch for this review ordered a commit of this file only, so it is
    committed with an explicit pathspec.
