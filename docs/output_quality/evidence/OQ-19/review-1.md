VERDICT: APPROVE
Reviewed: oq/OQ-19-stage6-refusal-notes 8d4bc9b7..d7b7cbf0 (code badaaea7 + 32c2a63b; src/tests unchanged by d7b7cbf0)
Reviewer: fresh Opus, read-only. Diff read before the RESULT doc. Probe: C:/t/vis-runs/scratch/oq/review-OQ-19/probe.py,
run through bounded_run on the tip (C:/t/oq/OQ-19) and on the base source (C:/t/oq/OQ-19-proof, src == 8d4bc9b7),
reports rv19-tip.json / rv19-base.json in that directory. No LLM, no network, no DB.

Findings (most severe first):

  [should-fix] src/t2pw/mapping/map_ids.py:7423 and :7468 (and docs/output_quality/results/OQ-19.md:139, open question 3):
    the merge only keeps prior entries whose namespace the gate does not strip. Two PathBank records carry the same
    namespaces (pathbank_compound_id, hmdb, kegg, chebi, ...), so in the realistic case the merge gives exactly what the
    old overwrite gave. Failure scenario (probe P2, same output on tip and base): a folded row "dihydroartemisinic acid"
    carries the OQ-14 refusal of 977 {pathbank_compound_id 977, hmdb HMDB0001264, kegg C00425, chebi CHEBI:17242}; at
    Stage 6 it ships ATP's four ids and the gate rejects them -> rejected_mapped_ids = ATP's four ids, the 977 record is
    gone, honoured_refused_ids no longer lists 977, and a re-stamped 977 is NOT stripped by OQ-15
    (_withhold_refused_identity removes {}). The C-078 pre-freeze veto still holds, because it compares namespaces only
    (compound_resolution.py:706-711). The test proves the merge only with a prior key the gate does not touch
    (tests/test_oq_19_stage6_refusal_notes.py:139, `pubchem`); its own REJ (:28) and ATP_REMOVED (:121) share every key.
    Not a regression: base loses the whole record in every case, the tip loses only the clashing entries, and the code is
    exactly what the brief asked for. Fix (docs only, bounded): RESULT section 7.3 must say plainly that a refused
    PathBank compound followed by a gate rejection of another PathBank compound keeps nothing from the first (OQ-15 value
    honour lost, C-078 namespace veto kept). The orchestrator should carry it as an open question with options: (a)
    accept; (b) store more than one value per namespace, which means changing the readers outside this boundary
    (compound_resolution.honoured_refused_ids, process_normalizer._carry_refusal_record `_scalar`, the lineage at
    map_ids.py:11407/:11442, which today skip or mis-read a non-scalar); (c) prior wins a clash. (c) is worse, because
    a pre-freeze lookup by the row's own name finds the gate's id again, so (a) is the right default.

  [should-fix] docs/output_quality/results/OQ-19.md:136 (open question 1) is false: "Real passes use the same paper text
    ... so no real case". Gap resolution calls map_payload with no paper_text (service/rag_orchestration.py:770), so
    every abbreviation row refused at Stage 2 meets the kept-note branch in that pass. Probe P1 on the tip: DHAA after
    Stage 2 is refused; in the gap pass it re-maps to 977 (pid 977, all four ids on mapped_ids) beside the kept
    "refused" note. The base pops the note in that pass. Stage 6 (with text) refuses again and both trees end
    identical (no 977, note refused, same rejected_mapped_ids). So the contradiction is transient, nothing reads
    mapping_meta.full_name, and no output changes, but the RESULT has to state this case instead of denying it.
    Fix: correct the paragraph (docs only).

  [nit] src/t2pw/mapping/map_ids.py:13022-13023: the comment says the kept note "is the one OQ-16 carried from a folded
    abbreviation row; it is the only reason the row ships unmapped". Both claims are wrong in some cases: in the gap pass
    (above) it is also the abbreviation row's own Stage-2 note, and a folded row can ship mapped under its own name with
    the note kept. Reword when this code is next touched. Not worth a re-commit on its own.

  [nit] docs/output_quality/results/OQ-19.md section 3 "Red without the fix": run OQ-19-b1 used a STALE copy of the test
    file. C:/t/oq/OQ-19-proof/tests/test_oq_19_stage6_refusal_notes.py is the badaaea7 version and differs from the
    committed file in two assertions (`out["mapped_ids"] == {}`; prior `hmdb` instead of `pubchem`). The conclusion still
    holds, as I checked by reading: both changed tests fail on the base at an earlier assertion (`_kept(out) == RECORD`,
    note popped; `got == {**prior, **removed}`, prior dropped), so the committed file is 9 red / 21 green on the base,
    the same split. The RESULT should say which copy ran.

  [nit] tests/test_oq_19_stage6_refusal_notes.py:113: the end-to-end fold test checks identity_admission only
    `if "identity_admission" in abbr["mapping_meta"]`. The emulated DHAA path writes no admission, so the check probably
    never runs. Keeping the admission is covered only by the synthetic ADM record (:29). Harmless here, because the diff
    does not touch identity_admission.

  [nit] tests/test_oq_19_stage6_refusal_notes.py:124: the parameter `shipped` of `_gate_compound` is never used.

  [nit] Study part 2 (study2.py, RESULT 5.2): 6 of the 7 pairs that gain the note are synthetic. They are given the
    full-name row's OWN saved ids as the "refused" record (DTB/FPP/DAPA/ART, i.e. refusing the right molecule), and the
    emulated DB maps none of those names, so part 2 only exercises the pop on an unmapped row. DTB cannot fold in a real
    run at all (the paper spells it "dethibiotin"). This is weak evidence, but enough: the pop changes an audit key
    with no reader in src/ (verified by grep: mapping_meta.full_name is written only by map_ids.py and
    process_normalizer.py:728-730; compound_confirm reads only query.full_name, which the fix does not keep). So the
    drawing and the SBML cannot change through it. A real DTB/KAPA/DAPA fold through Stage 2 should NOT be demanded
    before merge: it needs the live PathBank DB, and for KAPA/DAPA the full-name row maps under its own name, so the gate
    merge is not reached. Leave it to OQ-80, and add the two facts above to RESULT 5.2.

  [nit, not this diff] mapping_meta.rejected_candidates is overwritten at map_ids.py:7438 / :7483 (and :12461), while
    compound_resolution.py:458 appends. It is an audit record only: no code promotes from mapping_meta.rejected_candidates
    (grep: writers only; the pool at :7322 reads the RESULT's rejected_candidates, not the row's). Each site is also
    guarded by `if candidates`, so an empty pass keeps the earlier list. Leaving it is not a defect of OQ-19, and it
    cannot bring back a refusal. It is a consistency follow-up only.

  [nit, pre-existing] honoured_refused_ids (compound_resolution.py:478-504) treats a name-gate (hard) refusal as soft when
    identity_admission.details files the same (namespace, value) only under identity_not_supported_by_source. Base
    behaves the same; this diff does not change it.

Checked and found sound:
  - Boundary: src changes only map_ids.py at the three named sites (+9/-3) plus the new test file. No other test file is
    edited, no golden-seam file, test_oq_14_abbreviations.py untouched. No cache, secret, DB host or
    *quarantine_report.json in the diff. Fatal ruff (E9,F63,F7,F82) is clean on both files.
  - Cause reproduced by me on the base source. Probe P1 base: the gap pass pops the note, the tip keeps it. P2: the
    overwrite and the merge behave exactly as described. The fix is at the shared site, so all three map_payload passes
    get it (postpipeline.py:643 and :1405 pass paper_text, rag_orchestration.py:770 does not). It matches no pathway,
    molecule or paper id.
  - Pop condition: only a dict with decision == "refused" survives. "REFUSED", ["refused"], non-dict and {} are popped
    (pinned). When a full name exists the note is still replaced. query is rebuilt every pass and query.full_name is not
    written for a kept note, so compound_confirm._ours cannot pick the full name up from a stale note. The kept note does
    not feed full_name_chosen, so the gate is not skipped because of it.
  - Merge semantics: always a new dict (no aliasing with report["removed_ids"], which the old code shared, and no
    mutation of a possibly cached prior dict). No prior record or a non-dict one gives exactly `removed`, and nothing
    gives {}, as before. The diff only adds keys, so it can never un-refuse anything compared with the base (base drops
    the whole prior record). On the reject path every shipped id is stripped anyway, so keeping prior entries never takes
    off an id the gate would have kept. The C-078 veto is namespace-based and gets the same or more namespaces.
  - No reader of mapping_meta.full_name in src (grep). Readers of rejected_mapped_ids: compound_resolution (OQ-15 values,
    C-078 namespaces, class-term withholding, which merges), process_normalizer carry (merges), the lineage (audit),
    _withhold_identity and reject() (both already merge). final_payload.py:191 goes through OQ-15.
  - The new tests test something: 9 of 30 fail on the base by reading (count and names match the b1 log), the other 21
    are pins. The committed file passes on the tip (f1, run after 32c2a63b).
  - Existing tests: the 6 focused failures are the same on base and tip. Their `E` lines are byte-identical after path
    normalisation (294 lines each, diff empty): the 3 known compound_resolution_extraction goldens, plus
    c075 corpus ("Pantetheine 4'-phosphate" drift), c100 5b and stage2_mapping_boundary compatibility_default, all
    corpus or base failures and not this task's. Suite s1: SMOKE 511, golden-seam 2/8/4/24, equivalence 8/14/6,
    vision 456+1 skipped, web 85, BW_EXIT=0.
  - OQ-17: its only src change is one `return ""` before `return full` in _paper_full_name, after the :7707 shape guard,
    so the full-name row returns "" on the first line with or without it (read from the OQ-17 diff). `git merge-tree` of
    d7b7cbf0 with d63f795c is clean. The m17c log (mp17b = 32c2a63b + OQ-17) shows 155 passed. OQ-17's own map_payload
    test (test_oq_17_long_form_word_count.py:109) uses a fresh row with no note, so the kept-note branch does not affect
    it. The brief's statement is true: the fix is correct with and without OQ-17.
  - Study part 1: 92 saved rows, 0 differ. eNOS is the only row with a prior record and a rejecting gate, and its prior
    equals what the gate strips. Kit replay byte-identical; as the RESULT says, by construction it cannot see this change.

Not checked:
  - A real-DB Stage 2 -> Stage 3 fold -> Stage 6 run, and the live runs (OQ-80): they need PathBank and/or an LLM.
  - I did not re-run the focused, base or suite tests; I compared the logs and reasoned about the stale base copy.
  - I did not run OQ-17's own test file on a merged tree (reasoned above), and did not re-run the check kit.
