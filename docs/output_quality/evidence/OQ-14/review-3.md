VERDICT: APPROVE
Reviewed: oq/OQ-14-abbreviations 7fc669f121282225f496db32edecc11a91739a8d..14db4e80 (code e72933e2; 14db4e80 adds docs only:
review-2.md, round2_measure.txt, test-f5.log, results/OQ-14.md). Whole diff: map_ids.py `_apply_full_name` only, new
tests/test_oq_14_abbreviations.py, docs/evidence. compound_confirm.py, data/ and every existing test file are byte-equal to the base.

Findings (most severe first):

  [should-fix, doc; the code fix is outside the boundary] docs/output_quality/results/OQ-14.md:41, :44, :115-117, :153-156
  (Open question 3, Not verified): the fold step that reviews 1 and 2 could not find is located. On the artemisinin order it drops
  the refusal record, so the doc's claim that `rejected_mapped_ids` survives is not true there.
  The step: Stage 2 `map_payload` (postpipeline.py:636) is followed by `normalize_process_payload(stage2_payload)`
  (postpipeline.py:769). Its alias rewrite plus `_dedupe_named_rows` (process_normalizer.py:727-742) folds "DHAA" into
  "dihydroartemisinic acid" and "DTB" into "dethibiotin". The saved runs record both folds in `initial_stage3_gate_report.json`
  `alias_example_mappings`. The merge is `_merge_dicts_keep_existing(primary, extra)` (:685-724). It keeps the first row's
  `mapping_meta` whole and copies only the extra row's keys the primary lacks.
  In merged_payload, "dihydroartemisinic acid" comes before "DHAA". I ran the merge on the real shapes (probe fold.py):
  - Base: 977, its mapped_ids and short_name DHAA land on the full-name row. This reproduces the delivered defect, and it is
    how 977 reached Stage 6 as a carried id.
  - Head: no id, no short_name. The fix reaches the output on this path.
  - Head, full-name row first (the artemisinin order): `rejected_mapped_ids` None and `refused_candidate` gone. Both survive
    only when the abbreviation row comes first.
  Failure scenario: the artemisinin paper. The DHAA row is refused at Stage 2 and folded at Stage 3. `final_mapped.json` then
  ships "dihydroartemisinic acid" unmapped, with no `refused_candidate` and no `rejected_mapped_ids`. Brief rule 2 ("reported
  with the candidate that was refused and why") is lost before Stage 6, not at the Stage-6 pop the doc names. The refused id
  still cannot come back: it was cleared from the abbreviation row before the fold, and the merged row is looked up by its full
  name.
  `test_the_refusal_record_survives_a_later_pass_over_the_renamed_row` builds a renamed row that already carries the entry. The
  real fold does not produce that shape in this order, so its docstring's "Artemisinin: ... The ids filed under
  rejected_mapped_ids stay" overstates it.
  Fix (doc, this task):
  - Name the step in "Not verified" and Open question 3.
  - State that the record is lost at the fold when the full-name row comes first.
  - Correct the docstring sentence, or say it covers only the rename-in-place shape.
  Code fix (outside the boundary, `pipeline/`): needs a brief, OQ-15 or new. In `_merge_dicts_keep_existing`, carry
  `mapping_meta.rejected_mapped_ids` (merged) and `mapping_meta.full_name` from the extra row when the primary has none. Add a
  test that folds a refused abbreviation row into an earlier full-name row.

  [nit] results/OQ-14.md:129-130 (Open question 2, mechanism): "the first word of the long form [must] start with 'P' and contain
  an 'i'" is wrong for the doc's own example: "phosphatase" has no "i". Schwartz-Hearst matches the "i" anywhere to the right
  (here in "inorganic"), and the "P" must start a word to its left, within the 4-word window. Option (a)'s cost line states it
  correctly.

  [nit] results/OQ-14.md:142: "committed code `e72933e2`". `round2_measure.txt` line 1 and `logs/oq/OQ-14-meas.log` line 1 say
  HEAD fc9253fa. The functions measured behave the same on both (e72933e2 only adds the `mapping_meta` pop), so the numbers
  stand. The label is wrong.

  [nit] results/OQ-14.md:70-73, :140 (DTB): "Not provable offline whether Stage 2's DTB did hit 1932" understates the evidence.
  - No PathBank name or synonym is "DTB": the offline names file has 267,523 rows, and none of its forms match (probe reach.py).
  - 1932's short name is "Dethibn".
  - The saved rows record 1932 only via `exact_normalized_name` (the row renamed "dethiobiotin") and the carried
    `pathbank_compound_id`.
  So a Stage-2 DTB -> 1932 hit could only have been fuzzy. Stage 6 never judges DTB: after the fold its rows are named
  "dethibiotin" / "dethiobiotin", and `_paper_full_name` returns "" for those.
  Open question 6 could also name the owner, OQ-15.

Judgement on the strict rule (a long form that is not a name may take an id away), asked by the orchestrator: does not block.
- The write-up is true apart from the nit above, and it is sufficient under RULES section 2: the cost is stated, pinned by
  `test_known_cost_a_long_form_that_is_not_a_name_takes_a_correct_id_away` (it asserts the real extracted string), and put to
  the product owner with measured options. Option (b)'s 10-of-127 count and its COFACTORS check match round2_measure.txt.
- I measured the cost the doc only names by category (probe reach.py, offline PathBank names, 29 papers under C:/t/vis-runs).
  There are 126 distinct long forms. The abbreviation names a PathBank row by name or synonym in 21 of them:
  - 5 are confirmed by their full name: MVA, SAM 921, ADMA 1183, NO 1867, cGMP 1013.
  - 16 are refused, and every one is a different molecule or a non-compound: AA -> 821 arachidonic acid, ART -> 7743 arsenate,
    AS -> 1549 arsenic, DHAA -> 977, MEP -> 7775/22654, DAPA -> 1058 diaminopimelate, Acc/ACC -> 17397, NCS, Pyc, DDI, FE, OTC,
    TCA -> 22766 trichloroacetate, PLA, ROS.
  No correct name or synonym hit is lost on any available paper.
- On the four study runs nothing measurably gets worse:
  - DHAA is fixed, and the fold probe shows the fix reaches the output path.
  - AA would lose arachidonic acid if Stage 2 hit it, which is a gain.
  - DTB cannot lose 1932 by name, synonym or short name (nit above).
  - Irinotecan has no spelled-out compound pair. Urea_cycle's Pi has none either.
- What remains is unmeasured reach: short-name-table and fuzzy hits, and unseen papers ("inorganic phosphate" is not a name
  of any PathBank row offline). That belongs to the live runs (OQ-80) and the PO's answer to Open question 2.

Checked and found sound:
- Test runner OQ-14-f5 (C:/t/vis-runs/logs/oq/OQ-14-f5.log), HEAD=e72933e2, matching the expected counts:
  - new 66 passed;
  - focused 235 passed plus 1 failed, the known `test_stage2_mapping_boundary.py::test_compatibility_default_keeps_stage6_structural_cleanup`;
  - golden 2/8/4/24; equivalence 8/14/6/8;
  - BW_EXIT=0, FINAL SURVIVING COUNT 0. The only dirt was an untracked review-2.md.
  The committed evidence/OQ-14/test-f5.log is byte-identical to it (CR-stripped). e72933e2..14db4e80 touches only 4 docs files.
- Review 2, blocking 1: tests/test_vis19_full_name_match.py is byte-equal to the base (`git diff 7fc669f1..14db4e80 -- tests/`
  lists only the new file). The known cost moved to the new file, asserts the real string, and has no empty-name parameter.
  "Existing tests edited: None" is true.
- Review 2, blocking 2: Open question 2 is rewritten with the mechanism, its reach, option (a) with its cost, option (b) measured
  (including COFACTORS), and the note that the reviewed row does not help. Offline, "inorganic phosphate" names no PathBank row
  (probe names.py), consistent with that note.
- Review 2, should-fix (mapping_meta id): `drop_meta_id` runs on every refusal (via `reject`) and on `changed`. It removes the id
  only when it equals the refused one. The two new tests fail on fc9253fa's code (logs/oq/OQ-14-newA.log: exactly those 2
  failed, 64 passed). By reading, they fail on the base too (decision `none`). The test uses `compound_resolution._db_id` as
  asked, and a different id is left alone.
- Review 2, outside-boundary items (now OQ-15): recorded truthfully in Open question 6 and not acted on in code.
- Review 1 items still hold on e72933e2:
  - `full_name_related` is gone, and the 51 WRONG_MOLECULE pairs are refused (I counted 51 entries; 66 tests in total).
  - `none` now applies only when no id was mapped.
  - The API branch confirms through `confirm_candidate` on the candidates that carry the mapped ids, keyed as
    `map_compound_all` writes them (`database`/`id`).
  - Every PathBank `status: mapped` literal (lines 1142-7513) carries `source: "db"`, so no DB result is misrouted.
- Brief rules: 1-2 (refuse unless the full name confirms; record `refused_candidate` and `rejected_mapped_ids`); 3 (a different
  confirmed record is used, by unchanged code plus `test_a_changed_id_leaves_mapping_meta_too`); 4 (no full name: `row == base`);
  5 (API judged; `not_checked` only for a DB id missing from its own candidates, which the resolver never produces).
- No molecule, abbreviation or paper is named in the code. No cache, secret, `*quarantine_report.json`, dependency, network or
  LLM call. Fatal ruff (E9, F63, F7, F82) is clean on map_ids.py and the test file. No golden-seam file is touched.
- Both deliverables read the same row. A refused row ships no ids and nothing is added from a database, so D-OQ1 is not engaged.

Not checked:
- Live behaviour (no DB, no network): what Stage 2 actually returns for DHAA, DTB, AA and KAPA, and what Stage 6 maps for
  "dihydroartemisinic acid". PathBank has no such name offline, so a fuzzy, ambiguous Stage-6 result could still get a
  `candidates[0]` id at pre-freeze. That is the separate fallback defect (Open question 5 / OQ-15), not made worse here: base
  shipped 977.
- Whether a persisted Stage-2 mapping report would hold the `full_name_refused` reason after the fold. The saved run folders
  contain no stage2_mapping_report file.
- Papers outside C:/t/vis-runs, and hits from the short-name table or fuzzy matching, which the offline names file cannot show.
- The nine older showcase pathways: no paper text, so they cannot be replayed.
- Probes (each a script run through bounded_run.py, 0 survivors, no network, no LLM): reach.py/.out, dtb.py/.out, fold.py/.out,
  names.py/.out in C:/t/vis-runs/scratch/oq/review3-OQ-14/. The first reach.py run failed on import (`-I` ignores PYTHONPATH)
  and was re-run with a sys.path line. The worktree is unmodified apart from this file.
