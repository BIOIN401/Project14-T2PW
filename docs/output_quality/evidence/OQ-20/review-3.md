VERDICT: APPROVE
Reviewed: oq/OQ-20-output-rules 6ca7a06f..58e8d191 (code f6b0bf3b; earlier code 711a10e2, 33411754, 35200f6b). Review round 3, fresh reviewer (did not do rounds 1 or 2).

Findings (most severe first):
  [should-fix] src/t2pw/clean_model/builder.py:226-236 (`_removed`, the ruling-(c) filter): the match is on name only. It ignores
    the step an actor drop names, and the kind of the removed row. So a true omission is hidden whenever an entity of that name is
    written anywhere in the model.
    Failure scenario, real data (artemisinin, PMC12022088):
    - final_mapped.quarantined_proteins has 4 records. map_ids took AaDHAADH(P26L) and AaDHAADH (enzymes + modifiers) off step
      "AaDHAADH(P26L) reaction" (DHAO -> DHAA) for no external id.
    - That step is not in the output. It was quarantined as duplicate_locked_reaction, and its saved row no longer carries them.
    - Both proteins are written because they sit on other steps (AA <-> DHAA). So the filter drops all 4 notes.
    - Base SBML (replay/base/artemisinin.sbml) had these 4 `t2pw:omission` entries. The head SBML (replay/after3) has none.
    - `mentioned_not_placed` does not carry them either. `recover_for_output` puts them in `unplaced`, but its `n in used` check
      (payload.py:530) removes them, and so does `_not_placed`, because the proteins are used elsewhere.
    - Net result: Stage 1's claim that they act on DHAO -> DHAA is now recorded nowhere in either deliverable.
    The same 4 notes are also hidden on the legacy `build_from_run` path (`sbml_from_run`, KGML from a run). That path puts
    nothing back, so the filter's premise does not hold there at all (probe2: artemisinin 37 -> 33).
    Cross-kind case, measured: urea_cycle "ornithine decarboxylase" is a protein orphan-drop note
    (not_referenced_by_any_surviving_process). It is hidden by a written protein_complex of the same name. Harmless there.
    Cross-kind case, harmful but hypothetical: a nucleic acid "bioB" removed as degree_zero while protein "BioB" is written.
    `casefold` makes the two names equal, so the gene's removal is hidden.
    Why not blocking:
    - ruling (c) explicitly accepted a name-based filter;
    - no drawn node, step or SBML species changes;
    - the base note gave only name and reason (sbml.py:887), not the step;
    - the dropped step's own removal is still listed ("AaDHAADH(P26L) reaction", duplicate_locked_reaction).
    Bounded fix:
    - Actor-drop records (`quarantined_proteins` with action dropped_from_reaction_actor_list / `process`,
      `quarantined_process_claims`, `withheld_reaction_actors`, removed_entities with `detail.actor_removed_from`): skip only
      when the model has that entity as an actor of the named step (resolve the process_claim pointer the way payload.py:464-468
      does).
    - Every other entity record: skip only when an entity of the same kind (protein/complex vs compound vs nucleic acid) has the
      name.
    - Add one test with the artemisinin shape: the actor is dropped from a step that is gone, and the protein is written on
      another step; the omission must stay.
  [nit] src/t2pw/vision/payload.py:344-346 (`_ITEM`): a list item is any 1-60 characters without , . ; ( ) / or a dash. So a
    following noun phrase counts as an item. Checked by running `_quote` on "Transporters such as P-gp and BCRP, and the
    carboxylesterase CES1/CES2 hydrolyse irinotecan.": it gives CES2 the role "transporter". Not seen on the five runs (see
    below). A later tightening could stop the list at the first item that contains a determiner or a second role noun.
  [nit] src/t2pw/vision/payload.py:464-468: a `quarantined_process_claims` pointer index (`/processes/transports/N/...`) is
    resolved against final_mapped, after the freeze. The record was written at map time, so if the freeze dropped an earlier
    transport, N names the wrong transport.
    The evidence equality check (payload.py:491) keeps this from attaching an actor the paper did not attach. The `reason` text
    can still name the wrong transport.
    Biotin is aligned: the 4 claims carry indices 0-3 against 4 transports, and their evidence matches.
  [nit] docs/output_quality/results/OQ-20.md:3, 39-46: the header lists only the first two code commits. The results table holds
    round-1 numbers (biotin `mentioned_not_placed` "0 -> 4 ... BioX, BioY"; it is 2 now, Acc and Pyc). The round sections below it
    give the current numbers, so this is stale, not false.

Checked and found sound:
  - Ruling (a), on the biotin paper text (`../01_source_text.txt`):
    - BioX is put back on "pimelic acid to pimeloyl-CoA (BioW)", enzymes and modifiers, with provenance "inferred" and its own
      Stage-1 evidence. The paper: "BioX (SAUSA_2368) may act as an acyl carrier protein involved in the synthesis of
      pimeloyl-CoA". That is the right step.
    - BioY is the transporter of all 4 output transports: "BioY-mediated biotin import", "biotin import via BioY",
      "BioY-mediated biotin uptake" and "BioY-mediated biotin transport". Each carries its own Stage-1 evidence ("biotin can be
      transported by the ECF-type transporter BioY", "BioY (SAUSA300_2233)", "BioY (biotin transporter)"). The paper describes
      BioY only as a biotin uptake/import transporter, and all 4 are biotin import. That is right. The cargo "glycogen" is the
      upstream mapping defect reported in round 2, not OQ-20.
    - The step comes from the drop record and must be unique by name in the output. The actor dict must be one distinct match in
      merged_payload, with equal evidence for process claims. Otherwise the actor is listed in `mentioned_not_placed` with the
      step and the reason. Tests cover all three outcomes: put back, the step not in the view, and 2 different dicts refused.
      Each put-back actor carries `output_recovery`.
    - In the drawing model: BioX is on the pimeloyl-CoA step, and BioY is on all 4 transports.
  - Ruling (b): RESULT doc, "Review 2 fix round" item 2, states that the "inferred" label reaches neither the drawing nor the
    SBML and that OQ-60/OQ-70 own it.
  - Ruling (c): the filter is implemented and tested (`test_the_sbml_does_not_list_a_put_back_row_as_omitted`, which fails
    without the filter). Its precision gap is the should-fix above.
  - `_quote` role words on the five runs, measured from the head kept payload, all roles correct:
    - urea_cycle: p75NTR is "receptor". Collagen has no role; p75NTR is the only urea entry with any role.
    - irinotecan 12-04 and 12-09: P-gp, BCRP, OATP1B1, OATP1B3 and OATP2B1 are "transporter" from the paper's two transporter
      sentences.
    - MRP2 has no role from the paper (only the abbreviation list names it). On 12-04 it has "transporter" from
      role_source "stage1 class", which is labelled as such; on 12-09 it has none.
    - biotin (Acc, Pyc) and artemisinin (8 entries): no roles.
  - The list-tie test (`test_a_list_tie_needs_list_items_between_the_keyword_and_the_name`) fails under the old 120-character
    rule (collagen would be "receptor").
  - PWML byte identity, by reading:
    - the only PWML call is `generate.pwml()` -> `_export_pwml(_pwml_view(v))`, which strips exactly the two output-only keys;
    - `view`/`keyed_rows` never read top-level keys;
    - since round 1's `git archive` A/B (with data/), the changes are output-only code (`_paper_recovered`, `_merge_recovered`,
      `recover_for_output`) and `builder._removed`;
    - `run_pwml_export` reaches `clean_model.builder` only through the final-payload fill, which never reads `model.removed`;
    - the `_flag_unknown` change is equivalent for any payload without `no_database_id`, which the PWML path never has;
    - head replays give the same PWML hash in rounds 1, 2 and 3 on all five runs. The before/after hash difference in
      `evidence/OQ-20/before` is the implementer's archive without data/, as round 1 proved.
  - Boundary: generate.py, payload.py, drawing_model.py (one pass-through key), builder.py (the no_database_id flag, the
    `_flag_unknown` sentinel test, and the ruling-(c) filter), tests/test_oq_20_output_rules.py, and tests/test_vision_checks.py.
    The test_vision_checks.py edit only changes s_7 -> s_6 in two text-surgery strings; the assertions are unchanged and the
    change is caused by the wrapper rule. No golden-seam file, process_normalizer or strict_quarantine is touched.
  - Round-2 findings fixed:
    - the collagen role;
    - omissions of put-back rows (biotin SBML: 22 -> 9 omission entries; the remaining 9 are true);
    - BioY put back;
    - fallback and refusal tests added;
    - both nits (`_paper_recovered` counts an actor only when its step is in the view; `_merge_recovered` lists one whose step
      is missing).
  - Drawing and SBML come from one `kept()` result. "Unknown" appears 0 times in the head SVG and SBML on all five runs.
  - Mechanics: no secret, no cache, no `*quarantine_report.json`, no new dependency, no network call and no LLM call in the diff.
  - Tests:
    - worker log tests_t4_round2.log on f6b0bf3b: oq20 17, vision 456+1 skipped, clean 94+1 skipped, normalizer 101, golden
      2/8/4/24; 0 survivors, BW_EXIT=0;
    - independent runner OQ-20-s5.log on 58e8d191: SMOKE 511, golden 2/8/4/24, equivalence run 8 / app 14 / default 6,
      vision 456+1 skipped, web 85; FINAL SURVIVING 0, BW_EXIT=0;
    - OQ-20-f3.log (focused, tree C:/t/oq/OQ-20): 212 passed, 1 skipped; FINAL SURVIVING 0, BW_EXIT=0.

Not checked:
  - No new base-vs-head PWML A/B. PWML identity was checked by reading the round-3 diff, plus round 1's A/B and the head replay
    hashes.
  - The nine older showcase pathways were not replayed. The drawings were checked by drawing-model names and counts, not by eye.
  - The urea_cycle `mentioned_not_placed` entries (68) were checked for roles only, not one by one against the paper.
  - Evidence: C:/t/vis-runs/scratch/oq/review-OQ-20-r3/:
    - probe.py / probe_out.json / probe.log: queue run, BW_EXIT=0; hidden omissions, put-back actors and roles on the five runs;
    - probe2.py / probe2.log: queue run, BW_EXIT=0; `build_from_run` hidden omissions;
    - quote_cases.py: the `_quote` edge sentences;
    - summ.py: a summary of probe_out.json.
