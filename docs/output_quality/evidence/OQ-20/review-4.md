VERDICT: CHANGES
Reviewed: oq/OQ-20-output-rules 58e8d191..d303c77d (code a57e7292: src/t2pw/clean_model/builder.py `_removed`, tests/test_oq_20_output_rules.py; task base 6ca7a06f)
Findings (most severe first):
  [blocking] src/t2pw/clean_model/builder.py:244-245,268: the `back` clause (`p[1] in back`) hides an actor-drop record whenever that actor
    carries `output_recovery` on ANY step. It does not check that the step named in the record was merged into the step the actor is back on.
    It applies to every actor-drop kind: `quarantined_proteins` drops, process claims, reaction actors and `removed_entities` with `actor_removed_from`.
    Failure scenario, run end to end through the real output path (recover_for_output -> G._kept -> build_from_payload, script
    C:/t/vis-runs/scratch/oq/review-OQ-20-r4/tcheck.py `scenario_end_to_end`). The freeze drops BioX (no id) from "A to B" and from "B to C".
    merged_payload.json has BioX once on A->B and twice, with different evidence, on B->C ("B to C" and "BioX reaction"). The put-back puts BioX
    on "A to B" and refuses to guess for "B to C", which is correct. Result on head: BioX is not on the drawn step "B to C". The
    `mentioned_not_placed` entry is dropped because BioX is "used" on A to B. The SBML omission (protein, BioX, process "B to C") is hidden by `back`.
    So the loss is reported nowhere. With the `back` clause removed (scratch copy `noback/`), the omission is listed, as it is on base 6ca7a06f.
    Two more checks show the same hiding: a drop from an unrelated gone step "X to Y", and a removed_entity_report record `actor_removed_from: B to C`.
    Real-data form: the artemisinin pattern that round 3 kept listed (AaDHAADH dropped from the gone duplicate "AaDHAADH(P26L) reaction" and
    not on its twin) gets hidden again as soon as AaDHAADH is put back on any other step.
    Fix: replace `p[1] in back` with a twin test. A record's step S is hidden only when S is not in the output payload, and the payload's
    `quarantined_locked_reactions` record for S names a twin T in the output, and (T, actor) is in `acts`. The twin T is either
    `merged_into.reaction_name`, or the kept step whose inputs/outputs equal S's `original_reaction` inputs/outputs.
    Biotin keeps 9: "BioW reaction" is `duplicate_locked_reaction`, its original_reaction is pimelic acid -> pimeloyl-CoA, which equals kept
    "pimelic acid to pimeloyl-CoA (BioW)", and BioX is an actor there.
    Tests: make tcheck.py's end-to-end, unrelated-gone-step and present-step scenarios into tests that expect the omission listed. Make
    `test_an_actor_put_back_on_a_merged_step_hides_its_drop_from_the_step_merged_away` carry the `quarantined_locked_reactions` record
    that makes "BioW reaction" a twin of "A to B". As written, that test passes for any put-back BioX whatever the step, so it encodes the
    over-broad rule.
  [should-fix] docs/output_quality/results/OQ-20.md "Review 3 fix round" item 1: says the record is hidden when the actor was put back "on the
    step the dropped one was merged into". The code does not check this (see above). Correct the text together with the code.
  [nit] builder.py:250-255: a process-claim pointer is resolved by index against the OUTPUT payload's processes. `map_payload` wrote it
    against the pre-dedup reaction list. On biotin, `quarantined_proteins` pointer /processes/reactions/6 is "BioW reaction" in
    merged_payload but "BioA reaction" in final_mapped, so the two index spaces really do diverge. A reaction claim placed after a deduped
    reaction resolves to the wrong step. If the actor acts on that wrong step, the omission is hidden. Scan of all 31 saved process claims
    under C:/t/vis-runs: 0 misresolve today (all on transports or before any dedup). The RESULT open question names only the payload.py
    side, and says "transport" where the shift comes from reaction dedup.
  [nit] builder.py:256-257: in `withheld_reaction_actors` records, `actor` is the actor dict (strict_quarantine.py:4273), so `cf(entry.get("actor"))`
    never matches `acts` and these records are never hidden. This errs the safe way: it can over-report, never hide.
  [nit] The RESULT gives legacy `build_from_run` only for artemisinin and biotin. Urea_cycle legacy goes from 93 to 92: the
    "ornithine decarboxylase" orphan-drop record is hidden because the complex "Ornithine decarboxylase" (ODC1, P11926) is written and is the
    enzyme of "ODC1 reaction". The hide is sound but not stated.
Checked and found sound:
  (1) Actor-drop records of `quarantined_proteins`, process claims and `removed_entities.detail.actor_removed_from` are hidden on (step, actor)
      membership, apart from the `back` clause above. Round-3 cases: artemisinin AaDHAADH / AaDHAADH(P26L) from the gone step are listed again.
  (2) Entity records are hidden only for the same kind group (protein+complex / compound / nucleic acid), and locations only when placed.
      The gene "bioB" vs protein "BioB" test fails on 58e8d191 and passes on head.
  (4) Omission counts measured by me with bounded_run, one pathway at a time. omis.py builds the SBML via G.generate and counts
      `t2pw:omission`; base and head are git-archive copies in C:/t/vis-runs/scratch/oq/review-OQ-20-r4/.
      - artemisinin: base 38 / head 37. The only difference is the "Unknown" placeholder note. No record is hidden on head. Legacy 37 / 37, identical lists.
      - biotin: base 23 / head 9 / without `back` 11. The 2 extra are the BioX drops from "BioW reaction". Legacy 20 / 20, identical lists.
      - urea_cycle: base 94 / head 92 (the Unknown note and ODC, see the nit above).
      - irinotecan: head 14. irinotecan-live: head 18. Both with no record hidden.
  (3) On biotin the `back` result is right: "BioW reaction" is a duplicate_locked_reaction twin of the kept pimeloyl-CoA step, and BioX is
      put back there. Only the rule's generality is wrong.
  (5) The tests run against scratch copies of builder.py: test 1 (gone step) and test 2 (cross-kind) fail on 58e8d191 and pass on head.
      Test 3 passes on 58e8d191 (the name-only filter hid everything) and fails only once the `back` clause is removed.
  (6) PWML is unaffected. `_removed` is reached only through build_from_payload / build_from_run. Model.removed is read only by
      export/sbml.py:887 and report.py:40. Neither the PWML exporter (pwml/, pipeline/) nor service/final_payload's fill or to_payload reads it.
  The delta touches only builder.py and the new test file. No existing test or golden-seam file is edited. No secrets, caches or quarantine
  reports are in the diff. No network or LLM call.
  Worker's tests_t5_round3.log at a57e7292: oq20 20, vision 456+1s, clean 94+1s, norm 101, golden 2/8/4/24, BW_EXIT=0, 0 survivors.
Not checked:
  Independent runner: C:/t/vis-runs/logs/oq/OQ-20-s6.log is empty (0 bytes, 18:52; still queued at 19:04) and OQ-20-f4.log does not exist.
  Runner pending.
  Base-tree counts for irinotecan (14) and irinotecan-live (18): I ran only head, and found no record hidden there.
  The PWML hash: not re-run. Unchanged by reading, since the delta is builder-only and PWML does not import it.
  The nine regression showcase pathways: not replayed.
