```
VERDICT: APPROVE
Reviewed: oq/F5-no-id-flag 7333dfc6..ebca5084 (code 90115247, pin 3e2c129e, merge e2151ffd of oq/integration 45356f7a)
```

Both blocking findings of review 2 are fixed. No blocking finding is left, and no should-fix inside this task.

## Review 2 findings
1. **Grouping: fixed.** `_mark_no_database_id` has no merge rule of its own any more. It reads `merged_named_rows`, `merged_by_id` and `merged_by_synonym` from `drawing_model.from_payload`, by row pointer.
   - Real payload (`vis34-selftest/leg-noir`), UniProt id taken off MenH, then off MenG: the one without the id is flagged in the drawing and in the SBML, the other is not.
   - Synthetic, both outputs: same KEGG id with the ChEBI on the first or on the second row (no mark); synonym pair with different KEGG ids (two nodes, the one without ChEBI marked); a protein that lists another protein (marked);
     three rows where the drawing merges only one pair (the pair marked, the third not). All right, selfcheck ok.
   - The new test `test_the_groups_are_the_drawings_own_not_a_second_copy` fails on the round-2 source (2babf3ff) at the MenG / MenH line and passes on the head. The other 7 tests of the file pass on both.
2. **Pin: fixed.** The fixture drawing gives `352cb46b...`. With the two `.mark.noid` CSS lines taken out it gives the old pin `0bfd3752...`, so nothing else in that drawing moved.

## Measured (my own script, head ebca5084)

| payloads | no id (my rule), drawn | flagged, drawing | flagged, SBML | false flags, node / species | drawing and SBML disagree |
|---|---|---|---|---|---|
| four oq-wA2 | 23 | 23 (biotin 3, irinotecan 1, urea_cycle 13, artemisinin 6) | the same 23; 36 species (one per place) | 0 / 0 | 0 |
| the same four, stages re-run on the merged code (`oq-F5-after4`) | 25 | 25 | the same 25; 45 species | 0 / 0 | 0 |
| nine older | 76 | 77 | 98 species | 0 / 0, UMP aside | 0 |

- The 25: OQ-18 took a ChEBI id off irinotecan and off SN-38, so both are now flagged. This comes from the merge, not from F5.
- UMP (lipid-a) is the 77th: its ChEBI 17277 is refused by the compound guard and the SBML writes no identifier for it. Intended, as in review 2.
- The distinct flagged SBML names are 24 and 26: biotin's misspelt alias of a molecule without ChEBI is a species of its own, and it is flagged too.

## The merge with OQ-70 / OQ-70b (e2151ffd)
No conflict, and no collision. OQ-70b changed where a regulator sits and which step gets it; F5 changed only `species_el` and the new `_no_id`. The committed merge equals a fresh `git merge-tree` of the two branches.
Integration 45356f7a against the head, 11 payloads (the four twice, menaquinone, lipid-a, ceramide):
- SBML: the only differences are the `t2pw:noDatabaseId` elements, and a layout height 24 px larger on irinotecan, lipid-a and ceramide (the legend line takes a new row).
- Drawing: every step, node and line is identical once the mark is removed.
- `output_checks.drawing_vs_sbml`: the same number of findings on both for each of the 11, and the first three of each are the same text.
- A regulator with and without a ChEBI id, on an enzyme the paper states (synthetic): flagged correctly in both outputs.

PWML, full worktrees at 7333dfc6, 45356f7a and the head: irinotecan, urea_cycle, artemisinin, menaquinone, lipid-a and ceramide are byte-identical on all three. biotin is refused on all three with the same PWML_IR_DUPLICATE_NAMED_ROW.

## Edited tests
One existing file is edited by this branch: `tests/test_vision_diagram.py:57`, the pin, listed in the RESULT doc with the old and new value. No golden-seam file, cache, secret or `*quarantine_report.json` in the diff.
The worker's log `OQ-F5-t4` is real: 161 passed, 0 survivors, 8 files, `test_vision_diagram.py` and `test_oq_70b_agree.py` among them, tree pinned to C:/t/oq/F5. Not repeated.

## Findings
No blocking, no should-fix.
- [nit] RESULT round 3 item 5: the "archive" PWML hashes differ from the earlier ones because the archive has no `data/`. The three full worktrees are identical to each other, which is the stronger proof (above).
- [nit] urea_cycle `Pi`: "!" covers 2 px of the label on 3 nodes (review 1 and 2, left as it is). Not measured again.

## Open, outside F5 (A6, its own task, described in review 2)
One drawn molecule that is two SBML species. Three of those species have neither the id nor the flag, because the molecule's other species carries the id: biotin `dethibiotin`, menaquinone `DMK`, lipid-a `2,3-diacylglucosamine-1-phosphate`.
F5 does not cause it, and flagging them would be false. The fix is one species per drawn molecule.

Boundary: `clean_model/builder.py` and `clean_model/export/sbml.py` are outside `src/t2pw/vision/`. Both are needed for the SBML half; the orchestrator has to accept them (reviews 1 and 2 recommend it, so do I).

## Not checked
- SMOKE and the golden-seam suites (the merge run's job). I ran no pytest; the F5 test functions were called directly.
- The dark theme, the HTML page, the band / cell / spine styles; no picture was looked at this round (review 2 did, and the mark's code did not change since).
- The nine older payloads ran without their Stage-0 context.
- My first dump run on the integration tree ended with exit 1 after one pathway, with no output or traceback. The rerun of the same script finished normally. Cause unknown; it was on integration code, not on this branch.

Scripts and logs: `C:/t/vis-runs/scratch/oq/review-F5-r3/` (m3.py, syn3.py, pin3.py, pwml3.py, red.py, dump.py, cmp2.py).
