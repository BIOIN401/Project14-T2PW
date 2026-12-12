VERDICT: CHANGES

Reviewed: `oq/OQ-43-reaction-keys` 590860e5..b5022bda (merge 318edb04 of 45356f7a; b5022bda is docs only). Delta review, 2026-12-12.

The merge resolution is right. The new `<>` reading, together with the `direction` key, breaks OQ-70's "no quote, not stated" rule
for the row shape this task exists for. The fix is one line plus tests.

## Findings (most severe first)

**B1 [blocking] `src/t2pw/clean_model/export/sbml.py:846-850` with `src/t2pw/clean_model/model.py:393,407`: a two-way step without a quote
is exported as stated by the paper.**
- `Reaction.from_raw` lowers `reversible` to `inferred` when there is no `reversible_evidence`, but not `direction`, which keeps the row's
  `paper` label. `_direction` skips the unquoted `reversible`, falls through to `direction: "<>"`, and returns `(True, stated)`.
- Failure scenario, run: a paper row `{reversible: true, direction: "<>"}` with no `reversible_evidence`.

  | tree | SBML `reversible` | `directionStated` | quote | drawing |
  |---|---|---|---|---|
  | oq/integration 45356f7a | false | false | none | two-way |
  | this head | **true** | **true** | none | two-way |
  | this head + OQ-72 | **true** | **true** | none | two-way |

- OQ-41 writes exactly that row when it finds no quote (`resolve_pair`, `merge_group`). I ran its `consolidate_reactions` on the clean merge
  of this head with `oq/OQ-41-consolidation` (2b431fc9). A copy whose lineage is `rag_literature` with a bare `reversible: true` comes out as
  a `paper_stated` row with `"<>"`, and the SBML says the paper stated it. Without OQ-43 the same merge says `false`, not stated. OQ-41's own
  test comment relies on that: "nothing is made up, OQ-70 labels it inferred".
- Second case, run: `{reversible: false, direction: "<>"}` without a quote gives SBML `true`, stated, while the drawing is one-way.
  Integration gives `false`, so this is a new disagreement.
- Review 1 (S2) warned that the `<>` reading must not bypass the rule. `docs/output_quality/results/OQ-43.md` says it does not; that is wrong.
- Reach today: no current stage writes an unquoted row, and none of the four study payloads has either key. Three older saved OQ-41 payloads
  (`oq41-kit-on`, `oq41-kit2-on`, `oq41-r2on`, artemisinin) do change from `false`/not stated to `true`/stated. It becomes live with OQ-41.
- **Fix:** give `direction` the same rule in `Reaction.from_raw`, by adding `("direction", "direction", "reversible_evidence")` to the loop at
  `model.py:407`. Keep the `<>` / `<=>` reading. I ran an in-memory version that lowers an unquoted `direction` to `inferred`: 8 of the 9
  OQ-43 tests pass, only the one in B2 fails, and the five OQ-72 SBML tests I ran pass on the merged tree.
- It also removes "`direction: ">"` alone counts as stated irreversible" (N1 of review 1).

**B2 [blocking, with B1] `tests/test_oq_43_reaction_keys.py:93`: `test_direction_both_ways_alone_exports_reversible` fixes the wrong rule.**
It requires an unquoted `"<>"` to be stated. It should have two halves: with `reversible_evidence`, `true` and stated; without it, `false`
and not stated. Also add the missing rows `reversible: true` + `"<>"` and `reversible: false` + `"<>"`, both without a quote. The existing
"rev no quote" row has no `direction`, which is why B1 was not caught. Correct the S2 sentence in the RESULT doc.

**N1 [nit] `tests/test_oq_43_reaction_keys.py:82`:** `test_merged_reversible_step_reaches_sbml_with_paper_provenance` passes on both old
trees, so it guards the rule but does not prove this change. On integration, `reversible` with a quote already reaches the SBML through OQ-70.
What OQ-43 still adds there is the `direction` key and the `<>` / `<=>` reading.

## Answers to the five questions

1. **KEYS union: correct.** All of `direction`, `reversible`, `reversible_evidence`, `stated_stoichiometry` and `stoichiometry_evidence` are
   there, with OQ-70's `EVID` set and `from_raw` rule. Against 45356f7a the whole `src` delta is the `direction` entry and the two arrow
   strings, so nothing of OQ-70 is lost.
2. **The fix survives with a quote; the no-quote half fails** when `direction` is present (B1). With a quote: `true`, stated, and the quote is in
   `t2pw:directionEvidence`, also end to end through OQ-41's consolidation and on its newer saved artemisinin payloads. `reversible: true`
   alone without a quote stays not stated.
3. **The `<>` / `<=>` reading is right as a reading.** Callers of `_direction`: the SBML reaction writer and `kgml.py:202`, so B1 reaches KGML
   too. `direction`, `reversible` and their evidence keys occur nowhere in the four study runs (`stage1_payload`, `merged_payload`,
   `final_mapped`). The clean-model SBML of the four `final_mapped.json` is byte-identical between integration and this head. Of the saved
   artemisinin `final_payload.json` files under `out/oq/`, only the three in B1 change. `<` stays `false`, not stated.
4. **S3 residual: known, harmless today.** The drawing draws `reversible: true` two-way without a quote and the SBML says `false`. No study
   payload has such a row. OQ-72 (8c4270a2) already closes it, checked on the merged tree: `drawn_direction` draws it one-way, and an unquoted
   `"<>"` gives two-way plus `reversible="true"`, not stated. Group E has to:
   - keep that function as the one reading for both outputs;
   - reword the legend "reversible step (stated by the paper)" (its `render.py:3507`), which is also shown for an unquoted `"<>"`;
   - drop its `sbml.py` comment that `direction` is a Reaction extra, which is no longer true after OQ-43.

   Without the B1 fix, OQ-72 exports an unquoted `"<>"` on a paper row as stated. Its own test misses this because its rows have no provenance.
5. **Tests:** the only test file this branch changes against integration is its own new one. The other test changes in the diff came with
   integration. The four golden-seam files are unchanged. Run on old code:
   - first parent 590860e5: 4 of 9 fail (KEYS union, no-quote rule, stated with its quote, direction alone);
   - integration 45356f7a: 3 of 9 fail (KEYS union, round trip, direction alone).

`git merge-tree --write-tree oq/integration HEAD` is clean (integration df666139, tree 7fec9e6d). OQ-41 merges cleanly with this head.
OQ-72 conflicts in `vision/checks/output_checks.py`, a file OQ-43 does not touch.
Focused log `OQ-43-m1.log`: 288 passed, 1 skipped, 0 survivors, right tree, run after the merge commit.

## Not checked

- I ran no pytest. The test functions were called directly from a script, through `bounded_run.py`. SMOKE has not been run on this merge result.
- The proposed fix was checked in memory against the OQ-43 tests and five OQ-72 SBML tests only, not against the OQ-70 or OQ-41 test files.
- KGML output was read in code, not generated. No served path (`vision.generate`) and no live run.
- The changes that came in with integration were reviewed on their own branches and were not reviewed again here.

Scripts and logs: `C:/t/vis-runs/scratch/oq/OQ-43/review2/` (`check.py`, `check2.py`, `run.log`, `run2.log`, `run3.log`; about 115 MB of extracted
source there can be deleted).
