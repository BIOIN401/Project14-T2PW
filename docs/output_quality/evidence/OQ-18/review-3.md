VERDICT: APPROVE
Reviewed: oq/OQ-18-chebi-crosscheck da9371b7..79a3df67 (delta review; code commit e8fc0f81, tests e8fc0f81 / 98995cd0 / b780f6ea, docs 79a3df67)
Reviewer: fresh independent Opus review, round 3, 2026-12-11. No code edited, nothing committed, no pytest run by me.

Location note: the changed line is `src/t2pw/service/final_payload.py:448` (now :451), not `map_ids.py`. This branch does not touch `map_ids.py`.

## Findings (most severe first)

No blocking finding.

[should-fix, docs only] docs/output_quality/results/OQ-18.md is incomplete for this round:
  - :104 still says "(27 functions)"; :47 says 46. The file has 46.
  - The run table stops at OQ-18-s3 (tree 4bcff8e6), so the RESULT names no green run of the code it ships. The runs exist in
    C:/t/vis-runs/logs/oq/ and need rows: f5 (4 failed, see next point), f6 and f7 (498 passed, 3 known base failures), mp2 (same), s4 (suite).
  - The first version of the nine-id test (98995cd0) failed in f5: `AMBIGUOUS_RENAME_TARGET: 9 distinct compound names canonicalize to
    'irinotecan'`. The RESULT does not say so, nor that b780f6ea also weakened its assertions (next nit). RULES section 6 asks for what did not work.

[nit] tests/test_oq_18_chebi_crosscheck.py:648: the nine-id test asserts only `keep + keep_flagged + dropped == 9`. The first version asserted
  the outcome. By the rule all nine must be dropped (names cmp0..cmp8 against "irinotecan", no formula, no KEGG reference), so `dropped == 9` and
  no `chebi_id` left is the exact assertion. As written, a second pass that counted wrongly or kept all nine wrong ids would still pass.
  Other tests do pin the drop on this path.
[nit] final_payload.py:448-451: on the restore path only the ChEBI report is renamed. `output_stages.reaction_anchoring` still describes anchoring
  that the restore discarded (seen on 13 restored runs below). This is older than OQ-18 (OQ-02 / OQ-40), and the top-level key
  `restored_after_resolver_error` warns the reader. Better to handle every stage report the same way in a later task.
[nit] final_payload.py:401-402: the docstring still says the restored payload is resolved "as the flag-off run would". A ChEBI pass now follows it.
[nit] evidence/OQ-18/red-without-fix-pd.txt quotes a line that passed, not the failing one. The real failure in OQ-18-pd.log is
  `AssertionError: assert ['105985', ...] == []`. The RESULT text describes it correctly.

## Answers to the questions asked

1. Does the second pass un-refuse an id, invent a name or id, or change an output that was right? No.
   - By reading: `_drop` only adds to `rejected_mapped_ids`; `_strip_id` only removes; no code in the stage writes an id or a name.
   - On data: I ran `prefreeze_with_final_fill` on the 4 study and 9 showcase payloads with the real pre-freeze resolver (no database), ChEBI from the
     committed answers, and a resolver that refuses 0, 1 or 2 times: 39 scenarios. 36 completed. In 3 (enterobactin, sour-taste, ent-item6 with two
     refusals) no stage had changed anything, so only two resolve() calls exist and the refusal propagates, the same with and without the fix.
   - In all 36: ids invented 0, refusals lost 0, name / PathBank / KEGG / HMDB changes 0, changes outside the compound rows 0.
2. Effect of e8fc0f81 (head against head with only that source change reverted):
   - Without it, two refusals ship irinotecan 105985, SN-38 161315, and CoA-SH and coenzyme A 1146900. With it, none of them ships.
   - On the 10 payloads that reach the restore after two refusals, the shipped ids equal those of the normal path.
   - All other differences are the new marks: `chebi_crosscheck`, `rejected_mapped_ids` and the removed ChEBI lineage source.
   - With 0 or 1 refusals every payload is identical with and without the fix. Only report keys differ, on the 3 payloads that reach the restore after one refusal.
3. Does the pass run after a resolver that can still fail? No. It runs on the returned result, and `run_stage_again` rolls a raising stage back. A third refusal propagates as before.
4. Network lost between the passes (restore path): contradicted ids are still dropped, because their records are in the cache. A 404 is never cached, so
   1146900 is then kept and listed under `unchecked_ids` with `fetch_error`. That is the agreed fail-open rule, and it is reported.
5. Do the new tests fail without e8fc0f81?
   - `test_the_last_resort_restore_path_is_checked_too`: yes (OQ-18-pd.log, and my own reverted copy shows the same defect on real data).
   - The nine-id test and the canary-refusal test: no, and they should not. They cover behaviour from 32058ef2. The nine-id test would fail without
     that commit (no `chebi_crosscheck_after_resolver` key). The RESULT claims a red run only for the restore test, which is right.
6. Merge with oq/integration fe7435fb: `git merge-tree` is clean (tree 510135b8). In `src` and `tests` the merge adds exactly OQ-18's four files;
   integration changed none of them since the merge base.
   - The 36 scenarios on the merged source give payloads and shipped ids identical to the branch head.
   - OQ-17 and OQ-19 in `map_ids.py` act earlier, at mapping time. OQ-17 drops a bad `query.full_name`, so the check has one wrong "paper name" fewer;
     the worst case is a keep that becomes a flag. OQ-16 and OQ-19 keep more earlier refusals, which this stage skips and counts. By reading only:
     saved payloads are past mapping, so a replay cannot show it.
   - The current integration tip a19c3fc3 adds docs only.

## Checked and found sound

- Callers: `postpipeline.py:1485` is the only live caller; the resolver works in place, so the pass judges the payload that is frozen.
- Readers of the renamed report key: none. `batch/driver.py:1782` only tests that `output_stages` is non-empty, and the check kit does not read the key.
- Boundary: source changes are only `final_payload.py` (the recorded amendment) and a docstring and spacing in `final_payload_chebi_check.py`. No existing
  test file and no golden-seam file edited. No cache, secret or quarantine report. No new dependency, network path or LLM call.
- RESULT rewording of "128 of 128" as a coverage count, "all four call sites", "judges every id again", and the boundary note: all true against the code.
- Logs read: f7 498 passed, 3 failed (the known `test_compound_resolution_extraction.py` base failures); s4 at 79a3df67: SMOKE 511, golden 2/8/4/24,
  equivalence 8/14/6, vision 456 + 1 skipped, web 85, SUITE_DONE.

## Not checked

- No test run on a merge with fe7435fb. OQ-18-mp2 used a merge with the older d2d7d4cc, which lacks OQ-17, OQ-60 and OQ-61. The merge result still needs its focused tests and SMOKE.
- A live run with the PathBank database or the live ChEBI service. My runs used no database, so the resolver stamped no new id on real data; that case is covered by the stub-resolver tests.
- SBML and drawing were not regenerated. The fix changes only ids both already read.

Scripts and logs: C:/t/vis-runs/scratch/oq/review-OQ-18-r3/ (`seam3.py`, `cmp.py`, `cmp2.py`, `head.log`, `nofix.log`, `merged.log`; survivors 0).
