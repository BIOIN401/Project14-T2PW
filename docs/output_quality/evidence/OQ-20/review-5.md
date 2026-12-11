VERDICT: APPROVE
Reviewed: oq/OQ-20-output-rules d303c77d..eb275b66 (code 48773560 + 31a2f9bf: src/t2pw/clean_model/builder.py `_removed`, tests/test_oq_20_output_rules.py; task merge-base with oq/integration 6ca7a06f)
Findings (most severe first):
  [nit] src/t2pw/clean_model/builder.py:264: `any(sides(orig))` excludes only an original_reaction with BOTH sides empty. The RESULT (Review 4 fix round, item 1)
    says "an empty side matches nothing", which the code does not do. Failure scenario: a locked record for gone step S with original_reaction inputs [] / outputs [B],
    and a kept step T with inputs [] / outputs [B] that has actor X: a drop of X from S is hidden. Not reachable on the five runs: I counted 0 kept steps and 0 locked
    records with exactly one empty side, and the output path removes steps with an empty side. Fix: `all(sides(orig))`, or correct the RESULT sentence.
  [nit] builder.py:266-267,277: the `claim_buckets` guard has no test (the RESULT says so). It detects only an index shift caused by a locked record that carries
    a `json_pointer`. The urea_cycle locked records carry none, and steps the output path puts back can also move indices in the output payload. It errs safe only
    in the dedup-with-pointer case. Today: 0 process claims on reactions in all five runs (biotin's 4 are on transports), so the replay is not affected.
  [nit] docs/output_quality/results/OQ-20.md "Review 4 fix round" item 1: "Legacy build_from_run, review 3 / now: ... urea_cycle 93 / 92". On the review-3 code (d303c77d)
    urea legacy is already 92 (my replay). 93 is the base (6ca7a06f) value. Item 5's "93 -> 92" (base to head) is right.
  [nit, pre-existing since round 3] builder.py:256-258: `acts` does not tell enzyme, modifier and transporter apart. The artemisinin record `/processes/reactions/16/modifiers/2`
    (AaDHAADH) is hidden because AaDHAADH is an enzyme on the twin. In these payloads the modifiers list mirrors the enzymes list, so nothing real is lost.
  [outside OQ-20, for the PO] artemisinin biology: in the frozen payload, AaDHAADH is an enzyme of "ALDH1-catalyzed oxidation of DHAO to DHAA". It came from
    "AaDHAADH reaction" (rxn_lock_007, merged_into that step). The gone step "AaDHAADH(P26L) reaction" is also DHAO -> DHAA, with AaDHAADH and ALDH1 as "inferred" (0.95)
    and P26L "extracted" (merged_payload.json:1611-1640). The paper says AaDHAADH "catalyzes the bidirectional conversion between AA and DHAA" and says ALDH1 oxidizes DHAO.
    So the DHAO -> DHAA assignment of AaDHAADH is wrong. It is already drawn and was not introduced by this branch (no output_recovery on that actor).
Answers to the brief's points:
  (a) The rule is implemented as specified. A twin is built only for a record whose step is not in the output payload (`gone in steps: continue`). T is `merged_into.reaction_name`
      or a kept step with equal (inputs, outputs). Only T present in the payload counts (`t & set(steps)`), and the record is hidden only if (T, actor) is in `acts`.
      A step that is present is hidden only by a direct (S, actor) match. The one exception is the empty-side nit above.
  (b) I ran the head test file, without pytest, against scratch copies of builder.py at d303c77d and at eb275b66 (C:/t/vis-runs/scratch/oq/review-OQ-20-r5/runtests.py).
      All 5 new or changed tests FAIL on d303c77d and PASS on head: merged-step test line 367, unrelated gone step line 375, drawn step line 385, end-to-end line 411,
      dict actor line 420. The other 19 runnable tests pass on both. The PWML monkeypatch test was skipped by my harness; the runner covers it.
  (c) My own replay, run one pathway at a time with bounded_run (om5.py; out/r4 and out/head). SBML omissions d303c77d -> head: biotin 9 -> 9, irinotecan 14 -> 14,
      urea_cycle 92 -> 92, irinotecan live 18 -> 18, artemisinin 37 -> 35. Legacy: biotin 20, irinotecan 14, urea 92, live 18, artemisinin 37 -> 35. These match after-round5/*.json.
      The only difference is two `AaDHAADH` records from "AaDHAADH(P26L) reaction" (/reactions/16/enzymes/2 and /modifiers/2). That step's original_reaction is
      DHAO -> DHAA. Its chemistry twin "ALDH1-catalyzed oxidation of DHAO to DHAA" has AaDHAADH. The 2 AaDHAADH(P26L) records stay listed.
      Biotin: "BioW reaction" is a chemistry twin of "pimelic acid to pimeloyl-CoA (BioW)", where BioX is put back, so the count stays 9.
      Judgement: hiding them is right. The (chemistry, actor) pair the drop names is drawn, so nothing the paper states goes unreported. What was dropped was itself an
      "inferred" assignment that the paper contradicts. The real defect is the drawn assignment (see the "outside OQ-20" finding), and listing the omission would not fix that.
  (d) Pointer index vs dedup: guarded, safe direction, untested (nit above). Dict actor in withheld_reaction_actors: fixed through `actor_name` and pinned by a test.
      Urea 93 -> 92: item 5 is correct; there is a column slip (nit above).
  (e) The delta is builder.py and the new test file only, plus docs. No golden-seam file is edited, and no existing test is edited in the delta. Nothing under pipeline/ or llm/ changes,
      there is no LLM or network call, and no cache or *quarantine_report.json is in the diff. `ruff --select E9,F63,F7,F82` is clean (one F401 `List` unused is pre-existing style).
      Worktree is clean at eb275b66.
  (f) The RESULT is truthful apart from the two wording nits above (the empty side and the urea column).
Checked and found sound:
  Callers: `_removed` is called only from build_from_payload (builder.py:369). Model.removed is read only by clean_model/export/sbml.py:887 (t2pw:omission) and report.py:40 (a count).
    service/final_payload.py calls build_from_payload but does not read `.removed`. PWML does not import clean_model.builder.
  Runner: OQ-20-s7 at eb275b66 gives SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 456+1s, web 85, BW_EXIT=0, 0 survivors. OQ-20-f5 gives 241 passed, 1 skipped, clean at eb275b66, 0 survivors.
Not checked:
  The PWML hash was not re-run (builder-only delta; PWML does not import it).
  The nine showcase regression pathways were not replayed.
  The pytest-run form of the test file was not run by me; I took it from the runner's f5 log.
