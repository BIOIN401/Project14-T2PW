# F3 core-A: the source router's frame (RESULT)

Branch `oq/F3-core-a`, cut from `oq/train-1` @ `7333dfc6`. Brief: v3 (`oq/F3-source-router` @ `20b31de8`, section 10.1), which supersedes the v2 plus review-2 text I started from.
Code head `6eda6b29`. No lookup, no model call, no network. `T2PW_SOURCE_ROUTER` is OFF; no existing flag reader, `conftest.py` or `llm_replay.py` was touched (C9).

## What was built

New `src/t2pw/service/final_payload_router.py`:

- **Gap record** `{id, kind, element, step, why, state, tries}` (id = kind + element + step by name, stable across passes) and **finders for all six kinds**, no lookup:
  `missing_id` (compound with no id; protein with no real UniProt; a `protein_complexes` wrapper with a component that has none, i.e. the PathBank "Unknown" sentinel, C5;
  "no ChEBI, has <db>" as a `listed_only` gap; the generated sentinel `proteins` row itself is skipped, its wrapper is the gap), `missing_participant` (Rhea `completion.source == "none"`
  except `direction_not_evidenced` / `spontaneous_reaction`; the Rhea outcome is the first try), `missing_step` (one gap per pair of disconnected parts of the main-molecule graph, steps and
  transports as edges, currency ignored, names unified through compound ids/synonyms; plus `open_ends`, reported, not counted: C8), `missing_place_or_transport` (OQ-42 `find_gaps(payload, None)` imported at run time),
  `missing_direction` (listed only), `unsourced_element` (F2's `db_sources`, `PaperText`, `quote_status` imported at run time; a step with no db source, no router source and no step or actor quote found in the paper text: C7).
- **Lookup statuses** `found / searched_nothing / not_checked` (+ reason from a closed list), `gap_status` (any `not_checked` and no `found` is "open, partly not checked", never "nothing found").
  I added one reason to the brief's list: `no_query_possible` (Rhea's own outcome for a step with nothing to ask).
- **Gate** (`ctx["_source_router"]`): closed with no fetcher (`no_fetcher`), `T2PW_FINAL_PAYLOAD_BUDGET_S=0` (`offline`), spent budget, open circuit; caps 8 per gap / 4 per source per gap, 3 errors per host, canary before "searched nothing", V4 deadline `min(120, job deadline - margin)`, 0 when closed. Builds no fetcher; `ctx["offline"]` is not read.
- **`write`**, the only door. Raises `SourceError` without a source (db name + accession; verbatim quote in a given text + PMID or file; rule name; a source named llm/model/guess/inferred/... is refused) and `WriteRefused` for a duplicate, a filled slot, or a step that already has a Rhea completion.
  Carriers (C2): `new_row` / `new_reaction` / `new_transport` -> `tier`, `provenance` by tier, `source_route`, lineage `gap_resolution`; `participant` -> `router_added` entry with its own source and `name_at_anchoring` so OQ-40's `current_name` joins the slot;
  `id` -> `router_ids`, **provenance untouched**; `conflict` -> `source_conflicts` (paper value kept); `corroborate` -> `corroborated_by` + lineage; `label` -> `tier` + `source_route` for what OQ-40/OQ-42 added. Every write is idempotent.
- **`sources_of(row)`** in F2's shape `{type, db|rule|quote, id, tier, verified, via}` plus `scope` (row / id / participant: a participant source does not source the step). **`ADDED_MARKERS`** and **`MARKER_ACTION`** (drop_row, drop_listed_participants, clear_listed_ids, leave); `markers_of(row)`.
- **Stages** `source_router_ids`, `source_router_fill`, `source_router_report`, placed by `install_stages` relative to the names of the stages present (tested over all 64 subsets of the other six stages). Report mode: the report stage labels OQ-40/OQ-42 additions (tier from their own `db_added.source`; a transport with only `inferred_transport` and no `db_added` is listed in `unsourced_added`, never given a source; `provenance` left alone), merges the gap list into `payload["source_router"]` by gap id (an earlier closed gap and its found tries are kept; a gap no longer found becomes closed; a second run on its own output changes nothing: C1), and deletes the shared gate. Offline, the only change with the switch ON is the `source_router` key.
- `T2PW_SOURCE_ROUTER_MODE=add` behaves as report and says so in `mode_note` (nothing to add with yet).

Edited existing files (one reason each): `service/final_payload_stages.py` (one `install_stages(STAGES)` call, last statement; it must stay last when OQ-18/41/42/F1 merge); `service/final_payload_reactions.py` (`_process`: a step carrying `source_route` or `router_added` is `already`, 2 lines); `service/final_payload.py` (`_restore_router_report`, called before each `resolve` of the two rollback branches, guarded). The `consolidate_reactions` skip waits for OQ-41.

## Verification (queue, committed tree, zero surviving processes)

| run | result |
|---|---|
| `tests/test_f3_router_core_a.py` + `test_oq_02_*`, `test_oq_40`, `test_oq_19`, all 14 `test_final_payload_*` files (19 files), tree `6eda6b29` | **525 passed, 1 skipped** (the skip is `test_f2_contract`, F2's hook is absent by design). The router file has 57 test functions (about 130 cases with the 14 bad-source and 64 stage-subset parametrisations) |
| first run of the same set, tree `e399e3d8` | 2 failed (a repeat id write raised instead of being a no-op; a gap id shared by two variants): fixed in `6eda6b29`, found by the queue run |
| SMOKE (tree `e399e3d8`; the later commit touches only the router module) | **511 passed** |
| golden seam | batch 2, c011 8, stage8 4, quarantine 24: all passed, unchanged |
| equivalence | run_pathway 8, app_vs_service 14, default_path 6: all passed, unchanged |
| `test_oq_40_rhea_anchoring.py` | unchanged and green (no default moved) |

Not re-run on `6eda6b29`: SMOKE, golden, equivalence (the golden files never reach the stages: `T2PW_FINAL_PAYLOAD=0` is pinned for them). Vision and web suites not run (not in this task's gate list).

**Four study payloads** (`final_mapped.json` of each run; script `C:/t/vis-runs/scratch/oq/F3/c-a/prove_study.py`; evidence `docs/output_quality/evidence/F3/core-a-study-off-on.json`): switch OFF, the payload with the router registered is byte-identical to the payload without it **and** to the input, on all four. Switch ON (report mode, no fetcher): the only new top-level key is `source_router`, every other key equal; a second pass over its own output is identical. All four OK.

| pathway | gaps | by kind (all open) |
|---|---|---|
| biotin | 12 | direction 9, id 3 |
| irinotecan | 9 | direction 8, id 1 |
| urea cycle | 31 | direction 15, id 13, step 3 |
| artemisinin | 18 | direction 12, id 6 |

The six proteins A3 counts without UniProt (BioF, BioD, AaDHAADH, AaDHAADH(P26L), glutamine synthetase, soluble guanylate cyclase) are all listed as `missing_id` gaps, the wrappers C5 describes. "No ChEBI, has <db>" lists M4, hydrogen carbonate, artemisinic acid / aldehyde, dihydroartemisinic aldehyde: exactly the five the review named. No `completion` exists on these saved payloads (anchoring was off), so `missing_participant` is 0 here.

**`unsourced_element` against the real F2 tip** (`oq/F2-source-count` code extracted to scratch, `find_unsourced` run on the four payloads with their paper text; `evidence/F3/core-a-unsourced-vs-f2-tip.json`): 4 + 2 + 3 + 3 = **12**, F2's baseline number for unsourced reactions. The first version of the finder read only the step's own `evidence` and gave 15; reading actors' quotes and accepting "fragments", as F2 does, gives 12. This is a script check, not a committed test (F2 is not on this tree; the committed test uses a fake F2 module).

## Tried that did not work

- First `unsourced_element` reading (step `evidence` only, verbatim only): 15 instead of 12; fixed as above.
- Writing the "no ChEBI, has <db>" list as a separate key: v3 puts it in the `missing_id` kind, so it is a `listed_only` gap now.

## Open questions

1. **`install_stages` must be the last statement of `final_payload_stages.py`.** Merging OQ-18/41/42/F1 will append their `STAGES.append` lines; if a merge puts one after the call, that stage runs after the report. Options: keep as is and say it in the merge notes (cost: a reviewer must look), or make `apply_output_stages` call `install_stages` itself (cost: touches the seam's contract).
2. `missing_direction` lists every step of these payloads (none carries `reversible` or `direction` at this point; PWML sets it later): 9 + 8 + 15 + 12 gaps of noise. Options: keep (brief says list), or open it only where a source disagrees with the paper (cost: needs lookups that are cut).
3. `missing_step` gap ids are built from the parts' representative names, so a gap changes id when a part grows; the old one is then closed as `no_longer_a_gap`, not as sourced. Acceptable now; core-B should close a bridged gap explicitly.
4. The F2 hook (`sources_of` called from `source_count.py`; reactome/kegg/go/pathbank in F2's `DB_ID`) is core-B's, per v3; `test_f2_contract` skips until it exists.
5. Tier 4/5 (outer) and tier 1 text reading are not here; `write` already accepts and verifies them, so outer needs no change to core.

## Existing tests edited

None.

## Not verified

SMOKE/golden/equivalence on the very last commit (see above); real network lookups (none exist); `find_place_gaps` against OQ-42's real module (tested with a fake module of its documented return shape, read from its branch source); behaviour with the other OQ stages actually merged.
