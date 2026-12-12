VERDICT: APPROVE
Reviewed: oq/OQ-18-chebi-crosscheck d328b6d8..435cf9d9 (code 78244480, test fix 9486d0de); merge preview with oq/integration ddfcc8f8
Reviewer: independent Opus review, 2026-12-11. No code edited, nothing committed.

## Findings (most severe first)

No blocking finding.

[should-fix] src/t2pw/service/final_payload_chebi_check.py:3 (stage placement) and final_payload_stages.py:130: the stage runs before
  the pre-freeze resolver, and the resolver can still stamp a PathBank `chebi_id` afterwards. When Stage 2 leaves a row novel, the
  resolver's DB match (`compound_resolution._resolve_compound_rows` -> `apply_compound_db_resolution`, called from
  `postpipeline.py:1485` after `maybe_apply_final_id_fill`) stamps the PathBank row's ids, ChEBI included. A live run never checks
  those ids. A replay of the saved `final_mapped.json` does check them, so the required behaviour "replay == live" (brief item 6)
  does not hold for these rows. Measured on the 13 payloads: 9 of the 128 shipped `chebi_id`s were stamped this way. Examples: urea_cycle
  `N-acetylglutamate` -> 12575 and showcase menaquinone `DHNA-CoA` -> 58897. These are the RESULT doc's two "extra" flags. The replay
  flags them; live they get no flag. All 9 ids are correct today. Failure scenario: a paper writes "SN38", the Stage-2 name gate
  leaves it novel, the resolver matches PathBank 40474 by synonym, and wrong CHEBI:161315 ships live with no check.
  Fix: this needs a file outside the boundary (a post-resolver hook in `final_payload.prefreeze_with_final_fill`). Record it as an
  open question for the PO in the RESULT doc. Do not change it inside OQ-18.

[should-fix] final_payload_chebi_check.py:75: `getattr(self.fetcher, "circuit_open", False)` is `_Budget.circuit_open`, which is true
  when ANY host's circuit is open (final_payload.py:89). Failure scenario: NCBI or QuickGO fails 5 times during the fill. The stage
  then asks ChEBI nothing, every id is reported "unchecked", the wrong ids ship, and the report says `stopped: ""`, which is
  misleading. This is fail-safe, so nothing is lost, but the check is silently skipped. Bounded fix: drop the `circuit_open`
  pre-check. `_Budget._call` already refuses per host, and the existing `refused` counter then sets `stopped`. Alternatively, check
  the ChEBI host in `open_hosts`.

[should-fix] final_payload_chebi_check.py:91 + sources.py:89: every 404 is treated as a final verdict. The code does tell a real 404
  apart from a network error: `UrllibFetcher` returns None only for HTTP 404, while timeouts, 5xx, 429, other 4xx and refusals raise,
  become `_NoAnswer`, and are kept as unchecked. So per request the behaviour is correct, and so is the test fix in 9486d0de (see
  below). The gap is a ChEBI API that answers 404 for every path, for example after EBI moves the backend route again (the old
  webservice is already dead). Then every correct id in every run is dropped as `chebi_id_not_in_chebi`. The test at
  tests/test_oq_18_chebi_crosscheck.py:342 pins exactly that behaviour for a route-less fake. The brief chose "404 = verdict", so
  this is not blocking. Recommended bounded fix: on the first 404, fetch one known id once (CHEBI:15377, water). If that also 404s,
  treat every 404 in the run as unreachable.

[should-fix] docs/output_quality/results/OQ-18.md:5, :50, :56 are stale or incomplete:
  - the STATUS line and the "Tests" paragraph still say no queued run produced a result, but f2, f2b and f3 are reported later in
    the same file;
  - the before/after SBML `CHEBI:` link counts that "Done when" requires are missing. My count, irinotecan, served SBML,
    committed answers: before 15 links, 5 distinct, of which 105985 appears 5 times and 161315 4 times; after 6 links, 3 distinct,
    with zero 105985 or 161315. KEGG C16641 (10) and C11173 (9) and HMDB0014900 (10) are unchanged, and so are species (23) and
    drawing compounds (10);
  - the live-ChEBI replay was not run;
  - the brief's tests test_oq_40, l6, l7, l8, vis30 and vis18 were never in a worker run. I ran them myself (below).

[nit] tests/test_oq_18_chebi_crosscheck.py:9: `List` is imported but unused (ruff F401).
[nit] final_payload_chebi_check.py:236: `_strip_fill_entry` matches the fill record on the row's current `name`. On a replay a
  resolver-renamed row no longer matches, so a fill record that claims a dropped id could survive. The SBML and the drawing are
  not affected.
[nit] final_payload_chebi_check.py:252: when `rejected_mapped_ids` already holds a different chebi refusal under both `chebi` and
  `chebi_id`, `setdefault` records nothing. The id is still stripped locally, but `honoured_refused_ids` does not know it.
  This is very rare.
[note, not this task] the dropped id remains in `enrichment.compound.cross_references.chebi_id` and in the Stage-2 ChEBI error
  entries. No exporter reads them (checked: `pwml/ir.py:914` reads only KEGG pubchem SIDs). Wrong compounds reported for the
  identity lane: DHAA 17242, MK 6619, UMP 17277, `fatty acid` 15756, `2,3-diacylglucosamine` 16942, APC 64860.

## Checked and found sound

- Boundary: code is limited to final_payload_chebi_check.py (new), final_payload_stages.py (import, registration, docstring) and
  tests/test_oq_18_chebi_crosscheck.py (new); the rest is docs and evidence. No golden-seam file and no other existing test edited.
  No secret, host, port, cache or `*quarantine_report.json` in the diff. No new dependency, no LLM, no DB in the stage.
- Registered before `reaction_anchoring`. The stage-seam rollback covers it, and the live caller (postpipeline -> prefreeze_with_final_fill
  -> maybe_apply_final_id_fill -> apply_output_stages) passes the budgeted fetcher, so cache=None means the on-disk Cache.
- Network failure, timeout, refusal, no fetcher and a non-record answer: the id is kept and listed under `unchecked_ids`. A record
  that makes `chebi_compound` raise also counts as unreachable. A 404 is never cached, and a cached negative is never read as a 404.
- Secondary ids, probed live, read-only: 5585 and 10743 return the water record, 2359 returns ATP, 13294 returns coenzyme A. So
  merged or secondary ids are judged on the primary record's names and are not dropped. Also confirmed live: 105985 is the urea
  C22H29ClN4O2, 161315 is Cys-Glu-Gly, 1146900 returns 404, and 80630, 8988 and 15346 are correct.
- A drop is never silent: it writes `rejected_mapped_ids.chebi`, the row mark `chebi_crosscheck` and a report entry with reason,
  ChEBI name and formula, row formula and KEGG xref. The PathBank, KEGG and HMDB ids stay. A drop strips the id from every tier,
  db_row and the lineage source. The C-078 resolver veto and the fill's `refused_id_value` keep it out (tested).
- Rows with a PathBank id take the resolver's legacy branch, so the namespace-level C-078 veto cannot cost them a rename. Checked on
  urea_cycle `CoA`, whose candidate-tier 1146900 is cleaned and whose top-level ids are untouched.
- Replay evidence, re-checked by identity: the only changed ids are irinotecan 105985, SN-38 161315, urea_cycle CoA 1146900 (candidate
  tier only) and showcase CoA-SH / coenzyme A 1146900, all of them truly wrong. No correct id was dropped. The 17 flags are all
  "kept". The 2 flags beyond the brief's 15 are correct ids (see the first should-fix).
- Drawing: the id merge stays correct. CoA-SH and coenzyme A still share KEGG C00010 and HMDB, so they stay one node.
- Test fix 9486d0de: the test was wrong and the code is right. `FakeFetcher` with no route returns None, which is the documented 404
  (clean_model_fill_fakes.py:9), so the two other kept ids were dropped. The new `fetcher=None` pass asserts dropped=1,
  unchecked=2 and the other rows byte-identical. That is stricter than before, not looser.
- Key tests fail without the fix. They import the new module, and the irinotecan, SN-38 and CoA rows carry no agreeing name,
  formula or xref, so the drop depends on the rule.
- Merge preview: a scratch worktree of ddfcc8f8 + 435cf9d9 at C:/t/vis-runs/scratch/oq/review-OQ-18/merge merged without conflict
  (the integration delta is one LEDGER line). Focused run OQ-18-rv1 through the queue
  (C:/t/vis-runs/logs/oq/OQ-18-rv1.log) covered oq_18, oq_02, oq_40, oq_15, oq_14, final_payload_{fill, default_seam,
  default_flip, meta, fix1, fix2, locations, writer_fixes}, l6, l7, l8_evidence, vis30, vis18, compound_resolution_extraction,
  service_run_pathway and clean_model_sbml. Result: 660 passed and 3 failed; the 3 are the known base failures in
  test_compound_resolution_extraction.py, which also show in the OQ-11, OQ-12, OQ-15, OQ-16 and OQ-17 logs. Survivors 0.
- Suite OQ-18-s2 on b8597dc8, spot-checked in the log: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 456+1 skipped,
  web 85, all passing. The later commits change only the test file and docs.

## Not checked

- Kit before/after (`oq.sh` / `oq_compare.sh`). The kit replays with no fetcher and the Rhea cache, so this stage reports every id
  as unchecked and changes nothing there. The kit cannot show OQ-18's effect without ChEBI answers in its cache.
- SBML counts on the showcase coenzyme-a payload: no run dir, so served SBML was not regenerated. Only irinotecan was checked.
- A live pipeline run. False-drop robustness beyond the 141 measured pairs, for example a correct id whose ChEBI names differ, on a
  row with no formula and no KEGG xref, is not measured. The urea_cycle 12575 row has neither and was kept only by its database name.
