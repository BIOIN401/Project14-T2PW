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

---

## Follow-up (Opus review 1 of core-A, brief v4 section 10.1 and 16): code head `5818e630`

Verification on the committed tree `5818e630`, queue, zero surviving processes: focus set (19 files) **557 passed, 1 skipped**; SMOKE **511 passed**; golden seam 2 / 8 / 4 / 24 passed, unchanged; equivalence 8 / 14 / 6 passed. This supersedes the "not re-run" line above. Study payloads re-run (`evidence/F3/core-a-study-off-on.json`): switch OFF is byte-identical to before on all four, switch ON adds only `source_router`, pass 2 identical (ALL_OK). Review file: `evidence/F3/core-a-review-1.md`.

| finding | what changed |
|---|---|
| B1 | `not_checked` in the section: steps with no `completion` and nothing the router added, reason `source_off` (anchoring switch off) or `no_answer`; `plugins.plugins_on` says which stages are on. Both reasons added to `NOT_CHECKED_REASONS` |
| B2 | `merge_gaps(previous, now, ran)`: an earlier gap whose finder did not run is kept as it was (a pass without paper text no longer closes the `unsourced_element` gaps) |
| B3 | `no_main_participant_on_a_side` is `not_checked: no_query_possible`. `several_fitting_records` and `enzymes_disagree` stay `searched_nothing` with the reason and a `candidates` list (max 8). **Decision:** not `found`, because brief v4 defines `found` as accepted and written (a `found` try on an open gap reads as closed) |
| B4 | `write`: whitelist of sources (`SOURCE_TIER`, `pathbank*`), tier must match the source, accession shape per source, placeholders refused; an `id` write checks `mapped_ids` aliases and a real UniProt/DrugBank id and needs a real value; a new row may not carry source carriers; `label_external_additions` lists a refused source in `unsourced_added` |
| S1 | gate per host (`open_hosts`), global time budget from `deadline`; bool fallback for fakes; V4 limit 120 s, PathBank 150 s |
| S2 | `gap_status` follows `state`; open with a `found` try is `open_found_not_written` |
| S3 | `_key` keeps Greek letters and (+)/(-) as words (stricter than `final_payload_reactions._nk`, which drops the signs; so not reused) |
| S4 | `missing_direction` only for steps with no `reversible`/`direction` and a truthy `_unevidenced_direction`; `listed_only` gaps counted in `listed_by_kind`, not in `open_by_kind` / `by_status` |
| S5 | `rolled_back_section` recomputes counts, `tiers={}`, `unsourced_added=[]` |
| S6 | same-name steps share one gap with `count` |
| D1 | stage 2 calls `fill_ids(payload, ctx, gate)` and stage 6 `fill(payload, ctx, gate)` of `final_payload_router_lookups` then `final_payload_router_outer`, imported at stage time. Absent (`ModuleNotFoundError` with that module's name) is `source_not_built`; a nested import error or a raise is an error: payload and ledger are restored and the next stage still runs. Gate ledger: `record(gap or id, try)` (alias `add_try`), `close(...)`. The report merges the ledger first; planned `not_checked` rows only fill sources with no outcome; `_merge_tries` never lets a new `not_checked` replace `found` / `searched_nothing`. A step holding `router_added` is a closed `missing_participant` gap. `plugin_status` in the section. Test with a fake lookup module: one closed id, one filled participant, one refused candidate, visible after pass 1 and unchanged after pass 2 |
| D5 | unset mode is `add`; `report` is explicit and calls no plug-in. With no plug-in module present, `add` writes nothing. Main switch still OFF, no flip |

Open points: `install_stages` must stay the last statement in `final_payload_stages.py`; a plug-in that raises is rolled back inside the router (finer than the seam's whole-stage rollback) and reported as `error`; `missing_step` ids use the representative name, so a renamed part gives a new gap id; a ledger stub made from a bare gap id that the finder never sees is closed as `no_longer_a_gap`. Not verified: any real lookup (none exists in core-A); the `final_payload_compartment_gaps` module is absent on this tree, so `plugins_on.compartment_gaps` and the OQ-42 gap path were tested with a fake only. One scratch script edit used `sed -i` on a scratch file under `C:/t/vis-runs` (not in the repo).

---

## Follow-up 2 (Opus review 2 of core-A, brief review 4): code head `064a353e`

Queue, committed tree `064a353e`, zero surviving processes: focus set (19 files) **573 passed, 1 skipped**; SMOKE **511**; golden 2 / 8 / 4 / 24; equivalence 8 / 14 / 6, all unchanged. Study payloads: OFF byte-identical, ON adds only `source_router`, pass 2 identical (ALL_OK; evidence file unchanged). Review file: `evidence/F3/core-a-review-2.md`. A test was added for each fix.

| finding | fix |
|---|---|
| N1 | the finder wins: a ledger `closed` only counts when the final payload no longer has the gap (else the gap stays open with its found tries, `open_found_not_written`); `_dedupe` keeps a shared gap open when any record is open, in either order; `_written` ignores a non-integer from a plug-in |
| N2 | a `missing_participant` gap of a step with no `completion` (and no router write) is kept as it was, decided per step; an unmatched ledger entry is closed only when its kind's finder ran |
| N3 | `_key` keeps (+)/(-) only at the start of a name: `NAD(+)` = `NAD+`, `(+)-catechin` != `(-)-catechin` |
| N4 | source names are exact (`pathbank_*` refused); tier must be an integer; `op: id` only for `ID_FIELDS`, value checked against the field's pattern and equal to the accession when both are the same database; upper-case `mapped_ids` keys count; `label` only on a row with `db_added` or an `added` participant |
| N5 | `rolled_back_section(report, payload)` recomputes `not_checked` from the restored payload and adds `rolled_back_note`; `final_payload._restore_router_report` passes the payload |
| N6 | `open_candidates_refused` |
| review 4 item 6 | same as N3 |
| review 4 item 7 | V4 (`v4_seconds`) closes on offline and no fetcher only; the shared fetcher's spent budget or open circuit no longer closes it |
| review 4 item 8 | OQ-42 gaps: the place is in the gap id (two ornithine gaps stay two), no reactome / pathbank try is planned, `searched_by: compartment_gaps` when that stage is on (OQ-42 is absent on this tree: tested with a fake) |
| review 4 item 2 (`CachedFetcher` stores a 404 for good) | **not core-A's**: the class lives in the fill layer, outside the core-A boundary, and review 4 assigns it to core-B. Not changed |

Not fixed (review nits): planned lookups in report mode still say `source_not_built` when the plug-in file exists (`plugin_status` has the truth); tier-5 rule names are not checked against `RULES` (outer's job); Greek letters outside the table of 8 are dropped; the B3 row above says a `found` try "reads as closed", which S2 has since replaced by `open_found_not_written`. Not verified: any real lookup, OQ-18's cross-check run through its own stage (simulated by a stage that drops the id), the merged stages of all branches.
