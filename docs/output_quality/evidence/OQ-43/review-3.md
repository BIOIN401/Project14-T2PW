VERDICT: APPROVE

Reviewed: `oq/OQ-43-reaction-keys` b5022bda..b39ccb24 (code 1b972b11). Delta review 3, 2026-12-12.

B1 and B2 of review 2 are closed. There is no blocking finding. One merge-order note for OQ-72 needs a decision before that branch merges.

## Findings (most severe first)

**M1 [should-fix, at the OQ-72 merge, not here] `tests/test_oq_43_reaction_keys.py:102-106` contradicts OQ-72.**
- OQ-72 (`oq/OQ-72-arrowheads` e4a78e8d, `export/sbml.py:1015-1021`) merges without a text conflict (tree 9f99b62f), but
  `test_direction_both_ways_without_a_quote_is_not_stated` then fails. I ran it.
- Cause: OQ-72 deliberately makes the SBML follow the drawn arrow. An unquoted `"<>"` gives `reversible="true"`, `directionStated=false`
  and a note. This branch gives `reversible="false"`, `directionStated=false`.
- Both never claim that the paper stated it, so OQ-70's rule on `directionStated` holds in both. They differ only in the `reversible` attribute.
- Whoever merges second has to pick one: keep OQ-72's reading and change this test's first assertion to `"true"` for the rows drawn two-way
  ("rev both no quote", "direction no quote"; "irrev both no quote" stays `"false"`), or make the drawing one-way without a quote as well,
  as OQ-72 already does for `reversible: true` alone.
- With this fix, OQ-72 no longer exports an unquoted `"<>"` on a paper row as stated (the gap named in review 2, answer 4).

**N1 [nit, known, not new]** Until OQ-72 is in, the drawing shows an unquoted `"<>"` or `reversible: true` two-way and the SBML says
`reversible="false"`, not stated. It is review 2's S3 residual. This commit brings the `"<>"` rows back to what integration already does.
No study payload has such a row.

## Checked and found sound

- **B1 closed** (`src/t2pw/clean_model/model.py:407`). Run on head, with paper rows:

  | row | b5022bda: reversible, stated | head: reversible, stated |
  |---|---|---|
  | `reversible: true` + `"<>"` + quote | true, true | true, true, quote in `directionEvidence` |
  | `reversible: true` + quote | true, true | true, true |
  | `reversible: true` + `"<>"`, no quote | **true, true** | false, false |
  | `"<>"`, `both` or `reversible` alone, no quote | **true, true** | false, false |
  | `reversible: false` + `"<>"`, no quote | **true, true** | false, false |
  | `reversible: false` + quote + `"<>"` | false, true | false, true |
  | `">"` alone, no quote | false, **true** | false, false (closes N1 of review 1) |

- **B2 closed.** The old test is split into a with-quote and a without-quote half, and the two missing rows are there. On source from
  `git archive b5022bda`, `test_direction_both_ways_without_a_quote_is_not_stated` fails and the other 9 pass. On head all 10 pass.
- **No side effect of the lowered label.** `Reaction.from_raw` is called only by `builder.py:348`. The `direction` Field is read only by
  `_direction` in `export/sbml.py:844`, which serves the SBML writer and `kgml.py:202`, so KGML follows the same rule. `vision/` reads the raw
  payload key, never the Field, so drawings do not change. Only `prov.label` and `prov.quote` change: the value stays and `to_raw()` round-trips.
- **No existing pathway gets worse.** The clean-model SBML is byte-identical between integration df666139 and the merge of df666139 with this
  head, on the four study `final_mapped.json` files and on 115 saved artemisinin `final_payload.json` files (119 of 119 hashes equal).
  Run directly, this head differs from integration on urea_cycle only (ten id lines on one compound). That comes from F5, which is in
  integration and not yet on this branch, and it is gone in the merge.
- **Merge with integration:** `git merge-tree --write-tree oq/integration HEAD` is clean (tree c58d25ec). Against integration its whole delta is
  `export/sbml.py` (one line), `model.py` and the new test file.
- **Merge with OQ-41:** clean (tree ab1e7d97). The OQ-41 branch head is now 0d7a3e58 (round 7), not 9c14489d, so I checked that.
  On the merged tree OQ-41's own `consolidate_reactions` turns an A->B / B->A pair with a quote into one step, and the SBML has `reversible="true"`,
  stated, with the verbatim quote. Without a quote OQ-41 now keeps both rows, and both export `false`, not stated. Its saved payloads that
  carry the artemisinin quote export `true`, stated; the three older ones without a quote export `false`, not stated.
- **Tests.** My one queued run, on the OQ-41 + OQ-43 merged tree (OQ-43, OQ-41 alternatives, OQ-70, OQ-70b and the clean-model model, KGML, SBML and
  builder files): 145 passed, 2 skipped, 0 survivors, log `C:/t/vis-runs/logs/oq/OQ-43-rv3.log`. Focused log `OQ-43-m2.log` on this worktree:
  289 passed, 1 skipped, 0 survivors, right tree.
- **Boundary and docs.** The code delta is one file plus the branch's own test file. No golden-seam file, cache, secret or quarantine report is
  touched. The RESULT section on review 2 matches the diff.

## Not checked

- SMOKE on the merge result was not run; it is still a merge gate.
- `tests/test_oq_41_consolidation.py` was not run on the merged tree, and OQ-41's source was read only where it writes direction and reversible.
- Integration, OQ-41, OQ-72 and this branch were merged in pairs, never all together.
- No drawing was rendered and no KGML file was generated for the no-quote rows; that part was read in code. No served path and no live run.
- I did not look up which 2 tests were skipped in my run.

Scripts and logs: `C:/t/vis-runs/scratch/oq/OQ-43/review3/` (about 145 MB of extracted source there can be deleted, as can `review2/`; the disk
has about 4 GB free).
