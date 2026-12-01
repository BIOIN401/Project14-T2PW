# VIS-21: harden the VIS-20 readers

Branch `vis/review-view-robust` from `webserver/refactor` d5067c13. Code commit `e04a4142`. Fixes review findings F1 and F2
of the VIS-20 post-merge review; F4 and F5 are doc notes in `VIS-20.md`. No PWML, SBML or stored-payload change (neither
writer imports the two readers).

## 1. What changed
- F2: `vision/payload.py grounded_ids` and `app/reaction_evidence.py _mapping` catch a guard failure on a row it cannot
  process (e.g. `mapping_meta.candidates` an int). Vision returns an empty id set; the review view drops all id fields of
  that row and shows "no identifier recorded". Never the raw row's ids (fail closed).
- F1: when a row is refused, `grounded_ids` hides only `mapped_ids` PathBank-key values equal to the refused id, not every
  PathBank key (the id is read the way the guard reads it, `_pathbank_id`).
- Tests (added to `tests/test_vis20_review_view_ids.py`, none edited): malformed row gives no ids and no exception in both
  readers; refused 21430 with 99999 in `mapped_ids` hides 21430, keeps 99999.

## 2. Proof
- Focused (VIS-20, VIS-18, reaction_evidence x3, vision_payload): 96 passed, BW_EXIT 0, 0 survivors (`logs/focused.log`).
- A/B `scripts/run_ab.sh` (VIS-20 script reused; base = d5067c13 readers, head = e04a4142) over 161 payloads, 3444 rows:
  review view and vision, 0 ids lost, 0 added, 0 changed rows (`ab21.json`, `logs/ab21.log`). Expected: F1 and F2 cases
  do not occur in the corpus (VIS-20 review found 0 of each).
- suite2 (`suite2.sh C:/t/vis21 vis21`, queued, RAM floor 4 GB): HEAD `d9a17312`, BW_EXIT=0, FINAL SURVIVING COUNT 0
  (`logs/suite2.log`). SMOKE 511; golden seams 2 / 8 / 4 / 24; equivalence 8 / 14 / 6; vision 370 passed, 1 skipped;
  web 85. The only STATUS line at start is the suite2.log the queue itself opened (otherwise clean tree).

## 3. Failed / dead ends / open questions
- A first tool call that mixed edits with a pytest command was blocked by the repo's test hook before running; edits were
  redone separately, tests only through the queue. No open product questions.

## 4. Review round 1 fixes (opus review: CHANGES_REQUESTED)
- F1 (blocking): my narrowing compared raw strings, so "pathbank_compound:21430", "21430.0", 21430.0, "021430" and
  "PW_C021430" showed again. On a refused row a PathBank-key value now stays only if it parses (prefix before the last
  ":" stripped, then the writer's `_to_int`) to a DIFFERENT int than the refused id; an unparsable value is hidden.
  Tests: every spelling x three PathBank keys stays hidden; a different id ("pathbank_compound:99999") still shows.
- F2: `except Exception` narrowed to (TypeError, AttributeError, KeyError, ValueError) in both readers; still fail closed.
- F3: new tests labelled VIS-21 (name or docstring). F5: `scripts/ab21.py` docstring and tag fixed.
- F4: round-1 logs were written outside the tree and copied in (`logs/round1/`).
- Proof at `8dbb0575` (code + tests commit, then docs): focused 121 passed; A/B again 161 payloads / 3444 rows, 0 lost,
  0 added, 0 changed; suite2 BW_EXIT 0, 0 survivors, STATUS empty: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6,
  vision 370 + 1 skipped, web 85.


## Review verdict and merge (orchestrator, 2026-12-01)

- Review round 1 (ws-reviewer opus/high, head `5398a99b`): CHANGES_REQUESTED. F1 blocking: the narrowing re-showed the refused id when it was spelled differently (`"pathbank_compound:21430"`, `"21430.0"`, `"021430"`, `"PW_C021430"`). Notes F2-F5. Review copy: `C:/t/rev-vis21-out/REVIEW.md`.
- Review round 2 (same reviewer, head `9d84f89e`): **APPROVE WITH NOTES**. The reviewer's probe hides every spelling of the refused id under all three keys, and a different id still shows. Of 14 bad-row shapes, two make the guard raise; both fail closed.
  - N1: an id that appears only in `mapped_ids`, in a form the writer cannot read, is not refused by the guard. This gap predates VIS-21 (VIS-20 behaves the same), and the PWML does not carry the id.
  - N2: an unreadable different id is also hidden. This fails closed.
  - N3: an import in the middle of the test module (style only).
  Review copy: `C:/t/rev-vis21-out/REVIEW-r2.md`.
- **Merged** as `f85afa86` (`--no-ff` of `9d84f89e` onto `7e0fc9fa`). The merge code equals the tested tree `8dbb0575`, so suite2 stands: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1, web 85, BW_EXIT 0, 0 survivors.
