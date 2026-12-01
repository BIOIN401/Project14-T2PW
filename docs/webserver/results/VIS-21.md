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
