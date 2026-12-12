VERDICT: CHANGES
Reviewed: oq/OQ-00c-kit-followups e0b6af91..d59603c0 (code b8670fff: output_checks.py +30/-9, tests +62; d59603c0 docs). score() read in full.
Reviewer: fresh independent Opus reviewer, review 4. Probes: C:/t/vis-runs/scratch/oq/review4-OQ-00c/ (rv4_enum.py, rv4_enum2.py, rv4_named.py,
  rv4_last.py and their .txt), all through bounded_run, 0 survivors each.

In one paragraph: both findings of review 3 are fixed as it asked, and nothing that was reported before is lost. But there is a FOURTH route, left
  open by review 3's own proposed fix: the enzyme route now refuses "m excuses itself", yet it still accepts the payload step's OWN main substrate or
  product as the evidence. Two reference steps of one enzyme that share a molecule (a branch point, or two consecutive steps) therefore excuse each
  other's products AND each other's record cofactors. This hides the error the kit exists to find: a wrong Rhea record chosen for a step. One
  condition closes it; I tried it on a scratch copy with no score change on 20 saved payloads and no test failure.

Findings (most severe first):

  [blocking] src/t2pw/vision/checks/output_checks.py:1520-1523 (`by_enzyme` in lumped_with; `ev - {m}`): the evidence that a sibling reference step is
    "also on" the payload step may be a molecule that the payload step has anyway as its own chemistry, under an enzyme the accepting step claims
    too. That is no evidence of a lump. Reproduced on real payloads of oq00c-f with the merged reference (rv4-named.txt), "integration" = the
    scorer of oq/integration with the reference's lists flattened:
      - artemisinin #7 (AOH -> AO; ADH1, CYP71AV1; T6, record RHEA:60712 = NAD+) given an NADP+ record: + NADP+ in, NADPH and H+ out.
        Head: wrongly_added [], T6 `partial` ("adds some of the right ones"). Integration: T6 `wrong`, NADP+ and NADPH. Excuser: T7, through AO.
      - artemisinin #4 (AO -> AA; T7, record RHEA:60680 = NADP+) given an NAD+ record: + NAD+ and water in, NADH and H+ out.
        Head: [], `partial`. Integration: `wrong`, NAD+ and NADH. Excuser: T6, through AO.
      - artemisinin #3 (AD -> AOH, a P450 step) + NAD+ -> NADH + H+: head [], `partial`; integration `wrong`.
      - irinotecan #2 (irinotecan -> APC, CYP3A4; I3) + NPC as an INPUT or an output: head []; integration (I3, #2, NPC). Same for M4, and on #3.
        I4 (same enzyme, same substrate) excuses it through irinotecan. This is review 2's branch point again, with one enzyme instead of two.
      - artemisinin #4 + dihydroartemisinic aldehyde AND acid, both as outputs: head [], T7 `not_anchored` (each is the other's evidence), although
        either one alone is now reported. Integration reports both.
    Smallest synthetic form: s1 a->b and s2 a->c, both E1; c added to the first payload step, either side: head [], integration (s1, c).
    Systematic count (every molecule of the reference and of its records, plus two invented, on both sides of every payload step that some
      reference step accepts; foreign to the accepting step; step names an enzyme; integration reports, head silent): artemisinin 30,
      irinotecan 12, urea 8, biotin 0. The invented molecules are always reported.
    Not the documented residual: these steps name enzymes, and a cofactor of another record, or a product on the input side, is not ambiguous.
      RESULT section 14 accepts only "consecutive steps sharing an intermediate (T5/T6/T7)" and #12. It says the class is closed; it does not say
      that the residual covers wrong cofactor records, nor that irinotecan has it.
    Bounded fix (scratch oc_v1.py): a sibling o reached by the enzyme may excuse only when the payload step names an enzyme of o that the accepting
      step does not claim itself. First lines of the loop at 1520:
          if not (plans[o]["want"] & enz_keys(p["who"])) - plans[sid]["want"]:
              continue
      That is what 'ASS1 and ASL' really shows: a second enzyme, not a second molecule. Result, run by me:
        * every case above is reported; of the 50 silent additions 40 are now reported, and so are 20 more on irinotecan #5 and #6 (I3's record
          cofactors) where integration is silent too;
        * 10 remain, all on a step that names a second enzyme: urea #12 (OTC + CPS1: ammonia, bicarbonate, ATP, ADP) and artemisinin #6 (ALDH1 +
          AaDHAADH: artemisinic acid). Plus 1 on a step naming no enzyme (#8). These are the honest residual: document them;
        * whole score() identical to head on 20 saved payloads (oq00c-d, oq00c-off, oq-wA2, oq42-m2, oq60-khead4) and on oq00c-f;
        * rows 2a-2d stay gone, 'U5 #9 fumarate' stays gone, all 44 tests of 00c and the 70 fixture-free tests of 00a pass.
      Cost, to state in the RESULT: a literal one-enzyme lump (a -> b + c for s1 a->b, s2 b->c, both E1) is reported for s1, as integration does.
    Tests to add: (a) s1 a->b, s2 a->c, both E1, c added to the first step as output and as input: (s1, c); (b) s1 a->b, s2 b->c, both E1, a cofactor
      that only s2's `complete` record lists, added to the first step: wrong for s1, not `partial`.
    How to check the next round: rerun rv4_enum2.py; a row with int "reports", an enzyme named and the step NOT naming a second enzyme is a failure.

  [should-fix] RESULT section 14: correct "class closed" and the residual list (see above), with the counts after the fix.

  [should-fix] the scorer never compares the SIDE of an added molecule (the `pm` and `extras` lines of the tier 2 loop: left | right): a sibling's or the step's own
    product added as a substrate is silent (reproduced: urea #12 + ADP as an input; for the own record, by reading and by the silent "own" counts). Integration does
    the same for the step's own molecules, so this is no regression. Name it in the RESULT with the open question on unmatched steps.

  [nit] `_name_variants` line 1124-1125: a qualifier in PARENTHESES is still an identity key: 'E3 (mitochondrial)' is found as 'E1 (mitochondrial)'
    and the step reads `equals`. Brief finding 5 in another spelling. Same in integration; no name in the four references or payloads has it.
    One filter (`_QUALIFIER.fullmatch`) on `m` closes it.
  [nit] the docstring of `_split_names` says what the code does; RESULT says "a digit on either side", it is "on both sides". A side effect:
    'CYP3A4,3A5' (no space) is no longer split; 'CYP3A4, 3A5' still is, so this costs nothing on the references.

Checked and found sound:
  - Review 3's two findings: closed for the cases named. Single additions of DHAO, DHAA, AD to #4, AO to #6, AA to #3, FPP to #3/#4/#7 are reported.
    ADS and CYP71AV1 share no key. The stated-sides route with m left out is right; I found no silent case that uses it alone with an enzyme named.
  - Nothing newly lost: no addition that e0b6af91 reported is silent at head (oq00c-f: artemisinin, irinotecan, biotin). On artemisinin 30 more
    are reported than before. For urea I compared the as-run score only (identical to e0b6af91).
  - False positives: wrongly_added on the four payloads is only (U2, #1, AMP), as before. Integration has 4 on urea. Rows 2a-2d are gone also with
    the oq-wA2, oq42-m2 and oq60-khead4 payloads.
  - Tests, run directly: on e0b6af91's scorer 3 of the 44 fail (the three review-3 defect tests) and 41 pass, the lump control among them; head 44
    of 44. This round removes or edits no test line.
  - f7 log, read myself: HEAD d59603c0, empty status; new 133 passed; old code (15316a65, not e0b6af91) 39 failed, 5 passed; vision 456 passed,
    1 skipped; ruff clean; every FINAL SURVIVING COUNT 0; BW_EXIT=0.
  - Kit oq00c-f vs oq00c-d: checks.json, final_payload.json, served.sbml, stages.json, drawing.json byte-identical on all four; score.json differs only in
    git_head. Same reference hashes, as the brief names them. Kit evidence copy equals the live kit except rhea_cache.
  - Boundary: output_checks.py, the layout_metrics.py one-liner, the two test files, docs. No cache, .env, settings or *quarantine_report.json; no
    golden-seam file; no pathway or molecule name in source code outside comments and docstrings.
  - Merge preview with integration cf1d7173: clean, tree c4cf7a84. Integration has not touched src/t2pw/vision/checks or the 00a tests since 15316a65.

Not checked: the trial fix through pinned_pytest, the vision chunk and the kit (the fix worker must); the 19 fixture-using 00a tests on it; transport
  additions (a second cargo does not reach the model, review 3); wrong ENZYME additions; a live run; SMOKE and golden-seam. 6 artemisinin additions are
  silent at head and reported by integration although the accepting step's own record lists them; I take these to be T2's `complete_parts`, which
  integration cannot read, but did not print them.

Rule slips (reviewer): the OQ50-WANTS-LOCK file appeared at 19:02:55 while I was working; I checked for it only at the start, so three short
  light jobs (rv4-iri2, rv4-named, rv4-last, under a minute each, no queue lock) ran until 19:04:26 after it was set. I also used `sed -i` on this
  file only. Bash heredocs wrote my scratch scripts and this file (none fed python). One scratch job hit the 300 s bound and was killed
  by the wrapper (0 survivors); I reran it in chunks. Nothing in the worktree changed except this file.
