VERDICT: CHANGES
Reviewed: oq/F3-core-a 7333dfc6..89ba93f0 (code head 064a353e; 89ba93f0 changes only RESULT), against brief v4 (10.1, 16), brief review 4 and core-a-review-2.md. Fresh reviewer, round 3.

N1 to N6 are fixed, each checked by its own scenario. Two blocking findings are left. Both show up only when core-A runs with the real core-B file (c725b284), and core-B may not edit the router. Each is a few lines. No redesign, no new full review needed: check the two fixes and the tests.

"Ran" = my scripts in `C:/t/vis-runs/scratch/oq/review-F3core3/` (`d.py` to `h.py`, logs beside them) plus review 2's `probe_a` to `probe_d` run again. bounded_run, sockets blocked, 0 survivors each. "Read" = from the code only.

## Findings, most severe first

**[blocking] P1. final_payload_router.py:91-94 (`ID_FIELDS`): the list takes the wrong UniProt field, so no UniProt id can reach the output.** Ran. Regression from the N4 fix.
- Core-B writes `field: "uniprot"` (as brief review 4 told it to). `write` now refuses it: "'uniprot' is not an id field the router fills". Through the real stages, a protein with exactly one reviewed fit stays open with `searched_nothing: write_refused`, and the row gets nothing. This worked on fa73e388, where core-B was tested.
- The field it does take, `uniprot_id`, is not read by the clean model (`clean_model/model.py:322` knows only `uniprot`). Ran on one real protein per study pathway, with its ids removed and written back: `uniprot` gives the accession 2, 2, 3 and 2 times in the SBML; `uniprot_id` gives 0 on all four. The gap would read closed while the SBML has no id.
- Fix: the key in `ID_FIELDS` is `uniprot`; refuse `uniprot_id`. Change the two core-A tests that use `uniprot_id` (:941, :1210) and add one that writes `uniprot`, then reads it through `Protein.from_raw`. The six compound fields are right: the model reads all of them.

**[blocking] P2. `_merge_tries` (:802) with `plan_tries` (:785): a planned placeholder overwrites the reason a lookup recorded.** Ran. This is core-B's finding 1, and it is a core-A bug.
- With core-B installed and the report stage run once more: `uniprot: source_down` becomes `uniprot: source_not_built`, and `no_query_possible` becomes `source_not_built`. `non_idempotent_stages` returns `['source_router_report']` on biotin, urea cycle and artemisinin. An empty list there is this package's own acceptance check.
- It also happens in normal use: an add run followed by a run in report mode turns 9 KEGG, 2 UniProt, 3 PathBank and 3 Reactome reasons on the urea cycle into "source_not_built". Those sources are built.
- **Core-B's proposed fix is not enough** ("keep an old `not_checked` over a new `source_not_built`"). With no fetcher the reason is the same word, but the recorded `query` is lost, so the real urea payload is still not idempotent (ran).
- Fix: `plan_tries` marks the rows it makes up (`planned: True`), and `_merge_tries` never lets a planned row replace a row that is not planned. A fresh planned row may replace an old planned one, and a new recorded outcome replaces an old `not_checked` as today. Ran as a patch: empty list and unchanged report on all four payloads (source silent, source down, no fetcher) and on core-A's own two test payloads.
- Test: a fake plug-in that records `not_checked: source_down` with a query, then the report stage alone, then a pass in report mode.

**[should-fix, same commit] P3. `write` can put back an id the row has refused, and is not all-or-nothing.** Ran. Core-B cannot hit either today (it checks refusals itself and writes no ChEBI id). Outer will write ChEBI ids (brief review 4, item 3).
- A row with `rejected_mapped_ids: {chebi: CHEBI:15422}` takes `chebi_id 15422`. Brief 4.1 says the router never writes an id the cross-check dropped. Fix: check `honoured_refused_ids(row)` in `op: id`, and compare repeats with `_idnorm`, so "15422" and "CHEBI:15422" are one id.
- `row[f] = v` comes before `_add_lineage`. On a row whose lineage is broken, `write` raises `LineageError` with the id already written. Core-B catches only `WriteRefused` and `SourceError`, so the whole plug-in would be rolled back. Fix: build the lineage first.
- The broken lineage comes from OQ-18, outside this task: `_strip_id` (`final_payload_chebi_check.py:258-262`) leaves a `database_grounded` / `direct` entry with an empty `sources` list when ChEBI was its only source, and `lineage.read` then raises. The entry should go with its last source. This needs an owner.

**[should-fix] P4. `sources_of` and `tiers` still count a dropped id.** Ran with OQ-18's real `_drop`: the row has no id, yet `sources_of` returns ChEBI `verified: True` and `tiers` counts 1. Fix: skip a `router_ids` entry whose value is no longer in the row's field. F2 would otherwise count that row as sourced.

**[should-fix] P5. OQ-42 gaps: `searched_by` follows the switch, not the search.** Ran with OQ-42's real module on the urea cycle: 7 gaps, 7 rows (was 5), so the id part of item 8 is right. But all 7 say `searched_by: compartment_gaps`, while OQ-42 asked its lookup for 2 of them and that lookup was down. `by_status` counts the same 7 as `open_not_looked`. The two statements contradict each other. Fix: take reason and lookup note from OQ-42's own stage report, or word it "handled by compartment_gaps" and give these gaps their own status word.

**[nit]** `router_added[].chebi_id` and the ids inside a `new_row` are not checked ("banana" passes).
**[nit]** After a rollback with anchoring on, `not_checked` says `no_answer`, though Rhea did answer. `rolled_back_note` gives the truth.
**[nit]** Still open from round 2: rule names are free text (outer's job), Greek letters outside the table of 8, names in non-Latin script share an empty key.

## The four core-A tests that fail with core-B installed

| test | core-A bug? | what must change |
|---|---|---|
| the three that call `non_idempotent_stages` | yes, P2 | the router. The tests stay as they are |
| `test_the_default_mode_is_add_and_with_no_plugin_installed_nothing_is_written` | no, the test assumes an empty tree | hide both plug-ins: `monkeypatch.setitem(sys.modules, name, None)` for each name in `RT.PLUGIN_MODULES`. The router then says `source_not_built` |

The same assumption about **outer** is in the tests at :1019 and :1065 (`fill:outer` / `outer` is `source_not_built`). They will fail when outer lands. Hide outer there in the same commit.

I reproduced the cause on core-A's own test payloads and on the study payloads. I did not run the four tests under pytest.

## Round 2, one by one

| finding | state | evidence (ran unless said) |
|---|---|---|
| N1 the finder wins | fixed | OQ-18's `_drop` on 1, 0, 10 and 1 ids: no gap still in the payload reads closed, second pass same report. Two rows or two steps of one name, either order: open. A bad `written` value: counted 0, stage not failed |
| N2 rollback, then replay | fixed | 5, 8, 7 and 8 participant gaps stay open, with anchoring off and with nothing answered. An entry of a kind whose finder did not run stays open |
| N3 `_key` | fixed | NAD(+), NADP(+), H(+), NH4(+), Na(+), K(+), Cl(-) equal their plain forms; the catechin pair stays two; `write` refuses NAD(+) beside NAD+ |
| N4 `write` bypasses | fixed as listed, but see P1 | `pathbank_gpt-4o-mini`, `pathbank (model's guess)`, "banana", 999 for CHEBI:15422, free field names, upper-case `KEGG`, tiers True / "3" / 3.0, a label on a paper row: all refused, payload unchanged |
| N5 rollback report | fixed | through the real seam: 9, 8, 25 and 12 steps listed |
| N6 refused candidates | fixed | `open_candidates_refused` |
| brief review 4, item 6 | fixed | same as N3 |
| brief review 4, item 7 | fixed | dead host or spent 300 s budget: PathBank 150 s, Reactome 120 s |
| brief review 4, item 8 | half | place in the id and no planned try: yes. `searched_by`: P5 |

## Checked and found sound

- Switch OFF: payload byte-identical with key order, four runs, anchoring off and on (ran). Same on a scratch merge with today's integration (793e0e3c), consolidation off and on (ran).
- Switch ON twice: same payload, empty `non_idempotent_stages`, without a plug-in, on both trees (ran). With core-B a full second pass is also the same; only the report stage alone is not (P2).
- Merged with integration, with a dummy plug-in adding participants and 3 bridges: the real consolidation (OQ-41) neither merged nor removed them in pass 2, four runs (ran).
- Drawing and SBML with the router ON and OFF: byte-identical, four runs (ran).
- Claimed numbers match `suite13.log`: HEAD 064a353e, clean tree, focus 573 passed / 1 skipped, SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, 0 survivors.
- Boundary kept. No existing test or golden file edited, no flag reader touched, no secret or cache in the diff, no network or model call.

## For the orchestrator

- **Merge conflict** with integration in `final_payload_stages.py`: keep both sides, `reaction_consolidation` first and `install_stages(STAGES)` as the last statement. The order then comes out as the brief wants (ran).
- Brief 6 asks `consolidate_reactions` to skip steps that carry `source_route` or `router_added`, "once OQ-41 merges". OQ-41 is now in integration, so that line is due. My dummy case passed without it; a bridge that duplicates a paper step was not tried.
- Core-B must be rebased on the fixed core-A and its tests run again: it was tested on fa73e388 only.

## Not checked

- I ran no pytest (brief: no heavy lock). Test numbers are read from the log.
- F2's real module against 064a353e: its current tip needs a file this tree lacks. `find_unsourced` did not change since round 2.
- Any live lookup, and PWML bytes with the switch ON (row 8 owns it).
