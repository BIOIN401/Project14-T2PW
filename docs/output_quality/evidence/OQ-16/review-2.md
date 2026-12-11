VERDICT: APPROVE
Reviewed: oq/OQ-16-alias-merge bc344d666dd7429dabb6dfbbcc09cf687e549b3a..9c7243f59377236a13a73a66e33f808d73c88033 (review 2, fresh)
Evidence (scratch, not committed): C:/t/vis-runs/scratch/oq/review-OQ-16-r2/ probe.py -> probe.txt (tip vs base copy pn_base.py,
30,000 fuzz pairs + 1,064 odd-shape merges), job.sh, study-r2rev.txt; log C:/t/vis-runs/logs/oq/oq16-rv2.log (queue, BW_EXIT=0, 0 survivors).

Findings (most severe first):
  1. [should-fix, outside boundary: report to orchestrator] src/t2pw/mapping/map_ids.py:13017-13021: Stage 6 (postpipeline.py:1405
     map_payload) re-maps every compound and pops `mapping_meta.full_name` when the row's name has no paper full name. A folded row
     named by the full name ("dihydroartemisinic acid", >4 chars, lower case) fails `_paper_full_name` (:7707), so the `full_name`
     note OQ-16 carries is dropped at Stage 6. The brief's second motive (OQ-14 rule 2, "reported with the refused candidate") is
     therefore still lost on the shipped row. `rejected_mapped_ids` survives, but the name gate (map_ids.py:7422, :7467) also
     overwrites it rather than merging it if it rejects on that row at Stage 6 (pre-existing). Neither is in this task's boundary.
     Record both as an open question or a follow-up for OQ-80.
  2. [should-fix, doc] docs/output_quality/results/OQ-16.md section 6, question 1: the narrowing still depends on row order, and the doc
     does not say so. Probe P2: the abbreviation refuses chebi 42280 and the full-name row ships it. With the full-name row first, 42280
     ships. With the abbreviation row first, the primary's refusal is kept whole, the `mapped_ids` union brings 42280 in, and OQ-15's
     `_withhold_refused_identity` strips it. P5: in a 3-row fold, the order of the extras flips the same outcome, because `primary` is
     the accumulated row. This matches the brief (abbreviation-first is "unchanged"), so it is not a code defect. Required behaviour 2
     ("same record either way") holds only when the primary ships none of the refused ids. Write this into the RESULT.
  3. [nit] process_normalizer.py:721,732: where both rows have the same id, the primary wins wholesale, so the extra's stronger
     refusal is weakened. P3: the primary soft-refuses kegg C1 (identity_not_supported_by_source) and the extra refuses it hard: the
     merged row leaves C1 un-honoured. A raw-key clash with a different value drops the extra's value (fuzz: 1,732 such cases; none
     loses a primary refusal). P4: the primary has its own admission note, so the extra's soft refusal is carried as hard. The brief
     sanctions all of these ("primary wins", "if both have one, the primary's stays"). It is an open question, not a fix.
  4. [nit] process_normalizer.py:742-753: the carried `identity_admission.rules` list is not filtered. P6: it lists `kind_conflict`
     although only an NIS-filed hmdb id was carried. map_ids.py:11348 then prints that rule in the lineage uncertainty text.
     The carried `full_name` is also kept when every refused id was narrowed. P9: the note says refused_candidate 977 on a row that
     ships 977. No id effect.
  5. [nit] Commit 42c7276f mixes docs/.../review-1.md into the code commit (RULES section 5.6: docs in a separate commit).

Review 1's five findings, checked on the code and by running it:
  F1 fixed: the admission note is cut to the added ids, so it cannot un-refuse. Fuzz: 0 cases where honoured_refused_ids(primary)
     is not a subset of honoured_refused_ids(merged). dethiobiotin is byte-identical to base again.
  F2 fixed: `shipped` is built from the `primary` argument (:707-713). The key-order test fails on base and passes on tip.
  F3 fixed: `full_name` is carried only when its decision is `refused` (:728). F4 fixed: RESULT question 3 records the C-078 /
     refused_row_synonym_match cost. F5: carried as RESULT question 4, correctly not changed.
Checked and found sound:
  - The diff touches only process_normalizer.py, the new tests/test_oq_16_alias_merge_refusals.py and docs. No existing or
    golden-seam test was edited. No cache, secret or quarantine_report file. No name, molecule or paper matching. No network
    and no LLM call.
  - The cause is real, and the one fix covers both callers unedited: `_dedupe_named_rows` :821 and strict_quarantine.py:2078
    (`kept.update`; the primary is not mutated, because the carry writes only the deep copy).
  - The fuzz checks held in all 30,000 pairs. No input is mutated. No non-meta key and no other mapping_meta key differs from
    base. No primary `rejected_mapped_ids` entry or honoured refusal is lost. No refused entry is invented. Nothing changes when
    the extra has no refusal record. The 1,064 odd shapes raise nothing (None, "", {}, a list or str of rejected_mapped_ids,
    bad details).
  - The tests test something: the new file run against base code gives 12 failed and 4 passed. The 4 passes are the by-design
    "unchanged" pins: no-refusal byte-identical, no-usable-meta, no false note, and cannot-un-refuse. On tip all 16 pass.
  - Runner logs check out. OQ-16-f2 @9c7243f5 (clean): 341 passed and 3 failed, the same 3 test_compound_resolution_extraction
    ids as focused-base. OQ-16-s2: SMOKE 511, golden-seam 2/8/4/24, equivalence 8/14/6, vision 456+1 skipped, web 85, 0 survivors.
  - The merge preview into oq/integration d328b6d8 is clean (scratch). The 16 new tests pass on the merged tree. No new file on
    integration reads the refusal keys.
  - The study replay on the merged tree is byte-identical to study-tip-r2.txt. The only row change vs base is biotin KAPA
    (+ rejected_mapped_ids kegg C01092). dethiobiotin = base. No id or status changes.
Not checked: the drawing/SBML kit replay (the worker could not run it on bc344d66; I did not run it either). The real DHAA/DTB
  fold (left to OQ-80). Finding 1 was checked by reading the code, not by running Stage 6. The scratch worktree
  C:/t/vis-runs/scratch/oq/review-OQ-16-r2/merge (merge staged, uncommitted) is still registered: removing it was denied, so
  please `git worktree remove --force` it.
