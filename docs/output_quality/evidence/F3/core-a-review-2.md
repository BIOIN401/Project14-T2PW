VERDICT: CHANGES
Reviewed: oq/F3-core-a 7333dfc6..fa73e388 (code head 5818e630), against brief v4 (oq/F3-source-router d36d9667, sections 5, 10.1 and 16) and core-a-review-1.md. Fresh reviewer, round 2.

Most of round 1 is fixed, and the plug-in hook works: a dummy core-B and a dummy outer ran as two new files with no edit to the router. Three blocking findings remain. Two are the failure this package must never have: an open or unchecked gap reported as "closed".
The third is a regression from the S3 fix. Core-B and outer may not edit this file, so all three belong in core-A. Each is a few lines. No redesign.

"Ran" = my probes on the four study payloads or on small hand-made ones: `C:/t/vis-runs/scratch/oq/review-F3core2/probe_a.py` to `probe_e.py`, logs `a.log` to `e.log`, bounded_run, sockets blocked, 0 survivors each. "Read" = from the code only.

## Findings, most severe first

**[blocking] N1. final_payload_router.py:993-994 and `_dedupe` (:563): a gap is reported closed while the final payload still has it.** Ran.
When the ledger says closed, the report sets `closed` even though the finder has just found the same gap in the final payload. The report stage is meant to describe the final state. Four ways to get there:
- **The cross-check drops the id.** Design order: `source_router_ids`, then `chebi_crosscheck`. I ran OQ-18's own `_drop` at its place on ChEBI ids a dummy core-B had written. The rows have no id again, yet the gaps read `closed, closed_by chebi`: urea cycle 10, biotin 1, artemisinin 1. They stay closed on pass 2.
- **Two rows share a name.** Real biotin payload: two compound rows "7-keto-8-aminopelargonic acid", both without an id. The dummy filled one; the shared gap reads closed while the other row has nothing. The report stage run again alone reopens it, so `non_idempotent_stages` returns `['source_router_report']`, which is this package's own acceptance check.
- **Two steps share a name.** With no ledger involved, `_dedupe` keeps the first record only. Two open steps "OTC reaction", router fills the first: `closed, count 2`. Fill the second instead: `open, count 2`. The urea cycle has 7 repeated step names; today no two of them are both open participant gaps (ran), so this one is shown on a hand-made payload.
- **A stage fails after a plug-in.** A plug-in that returns `written: ["x"]` makes `_written` raise. The seam restores the payload but not the ledger: 0 ids in the payload, 10 gaps reported closed.
- Fix: the finder wins. A ledger `closed` counts only when the finder no longer finds the gap; if it still does, keep the tries and leave the state open (`open_found_not_written` already exists for this). In `_dedupe`, one open record makes the shared gap open. Make `_written` tolerate a bad value. Test the first three cases.

**[blocking] N2. B2 is fixed for two kinds only: `missing_participant` gaps are still closed when Rhea did not judge the step (`ran`, :981; `merge_gaps`, :803).** Ran.
- Scenario: the pre-freeze resolver refuses, the stages are rolled back, and the gap list is put back without the `completion` keys. The saved payload is then replayed with Rhea anchoring off, or on with no answer.
- Wrong output: every open participant gap becomes `closed: no_longer_a_gap` (biotin 5, irinotecan 8, urea cycle 7, artemisinin 8 = 28). The same report lists those steps under `not_checked`.
- The ledger has the same hole (:986-988): an entry whose kind's finder did not run is closed too. Ran: an `unsourced_element` gap with F2 absent and a `not_checked` try reads `closed`.
- Fix: an earlier `missing_participant` gap of a step that has no `completion` now stays as it was (decide per step; do not use the `steps` list, it is cut at 50). Close an unmatched ledger entry only when its kind is in `ran`. Test the rollback-then-replay case.

**[blocking] N3. `_key` (:136) turns "(+)" and "(-)" into words anywhere in the name, so "NAD(+)" and "NAD+" are now two molecules.** Ran. Regression: `_key` at 6eda6b29 dropped the signs, and so does `_nk`.
- Wrong output: `write` adds participant "NAD(+)" to a step that states "NAD+", "H(+)" beside "H+", and a compound row "NAD(+)" beside the row "NAD+". The same goes for NADP(+), NH4(+), Na(+) and Cl(-). Rhea writes these names with "(+)", papers without. The writer's promise is "reused, never added twice".
- The brief asks for a **leading** (+)/(-) only. Fix: keep the sign only at the start of the name. Test `_key("NAD(+)") == _key("NAD+")` together with the catechin pair.

**[should-fix, same commit] N4. `write`: what still gets through.** Ran.
- `source="pathbank_gpt-4o-mini"` and `source="pathbank (model's guess)"`, tier 2, accession "1": accepted, because any word that starts with "pathbank" passes (:366). `sources_of` marks such a source `verified: True`. "pathbank_curated" appears only in this module's comment and its own test, not in other source code or the brief. Use an exact name list.
- `op: id`: any field name is accepted (`provenance`, `KEGG_ID` over a filled `mapped_ids.kegg`, `Uniprot_ID` over a filled UniProt id). So are the value "banana" as a `chebi_id`, and value 999 with accession CHEBI:15422. Accept only known id fields, check the value with the `ACCESSION` pattern of its database, and require value = accession when both are the same database.
- `op: label` on a plain paper compound is accepted: the paper's row then carries `source_route`, whose PWML action is `drop_row` (C2). Require `db_added`, or `added` on a participant.
- `_slot_filled` does not see an upper-case `mapped_ids` key ("KEGG"), though `compound_ids` does. The four payloads have lower-case keys only.

**[should-fix] N5. `rolled_back_section` (:1009) does not say that the Rhea results are gone (second half of S5).** Ran: after the rollback 0 steps hold a `completion` (of 9, 8, 25 and 12), but the section has `not_checked: {}`. Steps Rhea had completed lost that and appear nowhere. Recompute `not_checked` from the restored payload.

**[should-fix] N6. A gap whose candidates were seen and refused counts as `open_nothing_found` in `by_status`.** Ran: the sentinel wrappers with a recorded UniProt candidate. The try itself is right. Give the count its own word, for example `open_candidates_refused`.

**[nit]** In report mode with plug-in files present, planned lookups say `source_not_built`; they are built and were not called. `plugin_status` has the truth.
**[nit]** Tier 5 accepts any lower-case word as a rule name ("llm_guess"). Outer should check it against its `RULES`.
**[nit]** Tier `True` and `3.0` are accepted as tiers 1 and 3.
**[nit]** Greek letters outside the table of 8 are still dropped: ζ-carotene and η-carotene share one key, as in `_nk`.
**[nit]** RESULT's B3 row says a `found` try on an open gap "reads as closed". Since S2 it reads `open_found_not_written`.

## Round 1 and brief review 3, one by one

| finding | state | evidence |
|---|---|---|
| B1 not checked shown as zero | fixed | anchoring off: 9, 8, 25 and 12 steps listed `source_off`; `plugins_on` is false. Incomplete after a rollback (N5) |
| B2 second pass closes gaps | half | real F2 and OQ-42 modules: no flip without paper text, none with both modules gone. `missing_participant` still flips (N2) |
| B3 wrong lookup statuses | fixed | GTP to cGMP step is `not_checked: no_query_possible`; `several_fitting_records` and `enzymes_disagree` keep their candidates |
| B4 `write` bypass | mostly | "gpt-4o-mini", accession "Unknown"/"None", wrong tier, id over a filled `mapped_ids`, a row with its own carriers: all refused, payload unchanged. Left over: N4 |
| S1 per-host gate | fixed | real `_Budget`, one dead host: that host `circuit_open`, another host open, V4 150 s and 120 s; a spent budget closes all |
| S2, S4, S6 | fixed | status follows `state`; `missing_direction` fell from 44 gaps to 8 and is counted apart; `count` is there (its state is N1) |
| S3 Greek letters and signs | fixed for the named pairs, breaks others | N3 |
| S5 rollback counts | half | counts and tiers recomputed; `not_checked` is not (N5) |
| D1 plug-in hook | hook works, report wrong in N1 | below |
| D5 default mode | fixed | unset is `add`; `report` calls no plug-in |

## The plug-in contract (D1)

Core-B and outer can be added as new files only. I put `final_payload_router_lookups.py` and `final_payload_router_outer.py` in a scratch folder on the package path and edited nothing: call order `lookups.fill_ids`, `lookups.fill`, `outer.fill`; a missing function is `no_function`; tries, candidates and closed gaps reach the report.
With stable answers a second pass gives the same payload on all four runs. Only N1, N2 and N4 would have forced an edit of the router later.

## The two reported deviations

1. `several_fitting_records` and `enzymes_disagree` as `searched_nothing` with candidates: **accepted**. Brief v4 section 5 defines it that way. Only the count's word misleads (N6).
2. `_key` stricter than `_nk`: **accepted for a leading sign, rejected elsewhere** (N3).
   Note for core-B: in the artemisinin data "(+)-amorpha-4,11-diene" and "amorpha-4,11-diene" both occur, and so do the two forms of artemisinic aldehyde. `write` sees two names there, so core-B must match with `same_molecule` before it writes, as 4.6 item 3 says.

## Checked and found sound

- Switch OFF: payload byte-identical with key order, against the stage list without the router, anchoring off and on, four runs (ran).
- Switch ON without plug-ins: twice gives the same bytes and `non_idempotent_stages` is empty, four runs, anchoring off and on. With anchoring off only `source_router` is added (ran).
- Drawing (SVG) and SBML with anchoring on: byte-identical with the router ON and OFF, four runs (ran). Open in round 1.
- The real pre-freeze resolver: same result with and without the new key, the section is untouched, and a replay afterwards changes no state, four runs (ran). Open in round 1.
- Rollback through `prefreeze_with_final_fill`: the list comes back with `rolled_back: true` (ran).
- Boundary: three small edits in existing source files, the new module, one new test file, docs. No existing test edited, no golden-seam file touched, no flag reader, `conftest.py` or `llm_replay.py`. No cache or secret in the diff. No network or model call.
- Claimed test numbers: the log `C:/t/vis-runs/scratch/oq/F3/c-a/suite9.log` names HEAD 5818e630 and shows 557 passed / 1 skipped, 511, 2/8/4/24 and 8/14/6, 0 survivors. fa73e388 changes docs only.
- The new tests do cover what they claim, by reading. They miss N1 to N3 because the fake plug-in never loses a write, no name repeats with mixed states, the B2 test uses `unsourced_element` only, and no name has an inner sign.

## Not checked

- I ran no pytest (brief: no heavy lock). The numbers above are read from the log.
- PWML bytes with the switch ON (row 8 owns it).
- The stages of the other branches merged together. OQ-18's drop was run through its own `_drop`, not through a full cross-check with ChEBI answers.
- Any real lookup; none exists in core-A.

## For the next round

Check N1 to N3 by their scenarios, and N4. `probe_a.py` (parts 5 to 7), `probe_b.py` and `probe_c.py` (C1 to C3) can be run again as they are.
