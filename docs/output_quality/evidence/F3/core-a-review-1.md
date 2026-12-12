VERDICT: CHANGES
Reviewed: oq/F3-core-a 7333dfc6..f095a3bd (code head 6eda6b29), against brief v3 section 10.1 and review-2 C1, C2, C9.

The structure is right: switch OFF is clean, the list is idempotent on the four runs, the boundary holds, and no test was edited. Four blocking findings remain. Three of them are the one
thing this package must never do: report "not checked" as "no gap", "closed" or "nothing found". Each fix is a few lines.

"Ran" = my probe on the four study payloads (`C:/t/vis-runs/scratch/oq/review-F3core/probe1.py`, log `probe1.log`; sockets blocked, the kit's Rhea cache, exit 0, 0 survivors).
"Read" = from the code only. My second probe was denied by the permission system, so nothing marked "read" was executed (see Not checked).

## Findings, most severe first

**[blocking] B1. final_payload_router.py `find_missing_participants`, `build_section`, `detect_plugins`: with Rhea anchoring off, "never checked" is shown as "no gap".** Ran.
- Scenario: `T2PW_SOURCE_ROUTER=1` with `T2PW_RHEA_ANCHORING` unset, its default. No step has a `completion`, so the finder returns nothing.
- Wrong output: all four runs report 0 `missing_participant` gaps, `kinds_not_built` does not mention it, and `plugins.reaction_anchoring` is `true`. With anchoring on, the same payloads have 5 + 8 + 7 + 8 = 28 such gaps.
- By reading, the same silence follows when anchoring is on but Rhea did not answer (`anchor_reactions` then writes no `completion`), and for one step whose outcome is `unavailable`.
- The module docstring promises the opposite ("recorded in `kinds_not_built`, never as nothing found"). RESULT notes the zero, but the report itself does not.
- Fix: steps with no `completion` (and no router source) are recorded as not checked, with their number and the reason. `plugins` says whether a stage is ON, not only registered. Test both.

**[blocking] B2. `merge_gaps`: an open gap is marked closed when its finder could not run.** Ran, with the real F2 and OQ-42 modules loaded from their worktrees.
- Scenario: pass 1 has the paper text, pass 2 (a replay) does not. The stage contract allows any ctx key to be missing in a replay.
- Wrong output: 9 open `unsourced_element` gaps become `state: closed, closed_by: no_longer_a_gap` (biotin 4, irinotecan 2, artemisinin 3), in the same report that says `unsourced_element: not_checked: no paper text`.
- The same code path applies to `missing_place_or_transport` when OQ-42's `find_gaps` is absent or raises (read).
- It is latent on this tree only because F2 and OQ-42 are not merged yet. It becomes live at the merge.
- Fix: give `merge_gaps` the kinds whose finder ran. An earlier gap of any other kind stays as it was. Test it with a finder that returns `([], why)`.

**[blocking] B3. `_REASONS_SEARCHED` / `_rhea_try`: Rhea is reported as searched when it was never asked.** Read.
- `_process` returns `no_main_participant_on_a_side` (final_payload_reactions.py:974) before any query is built. The router records that as `searched_nothing`.
- Real case: the GTP => cGMP step of the study set (`results/OQ-40.md` line 218). Today the other unbuilt tries keep the gap "partly not checked". Once core-B's sources answer, it becomes `open_nothing_found`.
- `several_fitting_records` (2 steps) and `enzymes_disagree` (1 step) also become `searched_nothing`, although Rhea had fitting records. The brief defines that status as "the service answered, no candidate".
- Fix: the first is `not_checked: no_query_possible`. The other two need a status or note that says candidates exist. The parametrised test covers `several_fitting_records` with the wrong expectation and does not cover the other two.

**[blocking] B4. `write` / `_route`: "raises without a source" can be bypassed.** Read.
- (a) The source check is a list of forbidden words. `source="gpt-4o-mini", accession="1", tier=3` passes: the row gets `provenance: db`, and `sources_of` returns it as a database source with `verified: True`. Any free text passes the same way.
- (b) The accession is only tested for being non-empty. `"None"`, `"Unknown"` and `"n/a"` pass. "Unknown" is the PathBank sentinel's own UniProt value, so this is a likely input.
- (c) The tier is not compared with the source: `source="rhea", tier=1` is labelled `user_input`.
- (d) `op: id` looks only at `row[field]`, not at `mapped_ids`. A row holding `mapped_ids.kegg` accepts a different `kegg_id`, and `compound_ids` then returns the new one. `_plan` refuses exactly this (`mapped_ids_filled`). The value "Unknown" is accepted as an id too.
- (e) A new row is copied with whatever it carries. `router_added`, `router_ids` or `corroborated_by` entries inside `target["row"]` enter without any check.
- Fix: accept only names in `SOURCE_TIER` (it exists and is not used here), with the matching tier; require `_real(accession)` and `_real(value)`; check the aliases in `mapped_ids`; refuse a new row that already holds a carrier key. Add these to `BAD`.

**[should-fix, before core-B] S1. `Gate.closed_reason`: one dead host closes every source.** Read. `_Budget.circuit_open` is true when any host's circuit is open, and `exhausted` is true after any single refusal.
  The fetcher's own rule (D-W23 c) is that a dead host never stops requests to another. A dead host during the id fill would therefore block UniProt, KEGG and Reactome for the whole run. Ask per host; use the deadline for "budget spent".

**[should-fix] S2. `gap_status`: a gap with `state: open` and a `found` try reads "closed".** Read. Brief 4.1 lists the sentinel wrappers with their UniProt candidates and writes nothing, so those gaps would count as closed in `by_status` and open in `open_by_kind`.
  Status must follow `state`; a found candidate that was not written needs its own word.

**[should-fix] S3. `_key` drops every non-ASCII letter.** Read. "α-carotene" and "β-carotene" give one key: one of their two gaps disappears in `_dedupe`, the step graph joins two molecules, and `write` refuses one as a duplicate of the other.
  The four study payloads have no non-ASCII compound name (ran), so no test or evidence shows it. A paper on carotenoids would.

**[should-fix] S4. `missing_direction` lists every step and says something untrue.** Ran: no reaction in the four payloads has a `reversible` or `direction` key, so 54 of 54 steps qualify. They are shown as 44 gaps, out of 70 in all.
- The reason given is `no_direction_evidence`, yet most steps have a quote. The real signal exists: `_unevidenced_direction` in final_payload_reactions.py.
- Effect on A2: none directly. These gaps are not `unsourced_element`, and F2 does not read `source_router` (grep). A reader can still be misled, because they are counted in `open_by_kind` and `by_status`, which A8 and the planned "open gaps: n" line of 7.3 would use.
- Fix: keep `listed_only` gaps out of both counts, and either use `_unevidenced_direction` or rename the reason to "direction not recorded".

**[should-fix] S5. `rolled_back_section` keeps numbers that are no longer true.** Read. `tiers`, `by_status` and `unsourced_added` still describe the labels and additions that the rollback removed. Recompute or drop them.
  Steps that lost their Rhea completion in the rollback have no gap either.

**[should-fix] S6. Steps that share a name share one gap.** Ran: the urea cycle has 25 steps and 15 distinct names (7 names repeat). The record does not say how many steps it covers or which. No participant gap was lost on these runs: 28 listed, and `results/OQ-40.md` gives 36 - 8 = 28.
  Add a count or the step's state to the record.

**[nit]** "Closed" mixes "a source closed it" with "no longer found". RESULT question 3 admits this for `missing_step`. A resolver rename between the live run and a replay could cause the same for any name-based id; I did not test that.
**[nit]** With the switch OFF the payload is identical, but the stage report gains three `skipped` entries, so `final_payload_fill_report.json` is not byte-identical.
**[nit]** `anchor_reactions` counts a step skipped by the new line under `already_anchored`.

## Checked and found sound
- Switch OFF: payload byte-identical, key order kept, to the same stage list without the router, with anchoring off and on, all four runs (ran).
- Idempotence: a second pass gives the same bytes and `non_idempotent_stages` is empty, all four runs, anchoring off and on, same ctx (ran). B2 is the case where the ctx differs.
- Switch ON with anchoring off: only the key `source_router` is added (ran). With anchoring on, rows also gain tier labels, as intended.
- Order: `install_stages` is the last statement; the real registry is ids, anchoring, fill, report. Placement by name is right by reading, and the 64-subset test covers it.
- Fail-open: `_run` restores the payload per stage; the raising-finder test exercises it (read).
- Restore: called before both `resolve` calls in `prefreeze_with_final_fill`, guarded, and a no-op with the switch OFF (read). Its only production caller is `postpipeline.py:1485`.
- The skip line in `_process` acts only on steps that carry router keys; nothing else on this tree writes those keys to a reaction.
- C2 carriers are separate; C9 holds: no existing flag reader, `conftest.py` or `llm_replay.py` touched, default OFF, no flip. No lookup and no model call.
- Boundary: five code and test paths plus docs, all allowed. No existing test edited; the four golden-seam files are untouched (name-status of the diff).
- Tests fail without the code, by reasoning: without the skip line the "bridge" step gets a `completion` and the assertion fails; without the restore call `sec["rolled_back"]` is a KeyError.
- RESULT matches the diff and says openly that SMOKE, golden and equivalence ran on e399e3d8, not on 6eda6b29. That commit changes only the router module.
- The worktree was clean after my probe.

## Not checked
- My second probe was denied, with no reason given. Following RULES section 3 I did not re-run it in another form. Not executed because of that: the writer bypasses (B4), the gate with the real `_Budget` (S1), S2, S3, the rollback on a real payload (S5),
  the real pre-freeze resolver after the stages followed by a replay, the runtime contract with the new key, and drawing and SBML with the switch ON against OFF. B3, B4 and S1 to S3 follow directly from the code; the last four items are open.
- I did not run any pytest. 525 passed / 1 skipped, SMOKE and the golden numbers are the reported ones.
- PWML output with the switch ON (row 8 owns it).
- Slip of mine: I created the first probe with a shell heredoc into a file, not with the Write tool as RULES section 3 asks.
