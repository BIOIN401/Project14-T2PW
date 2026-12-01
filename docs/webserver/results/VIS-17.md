# VIS-17: SBML exporters refuse the compound ids the PWML writer refuses

PO ruling 2026-11-30: "fix the wrong mapping ID for sure" (VIS-13 open question 4, VIS-15 SBML note).
Branch `vis/sbml-id-guards` (worktree `C:/t/vis17`), cut from webserver/refactor `842375b7`. Evidence `docs/webserver/evidence/VIS-17/`.

## 1. Field map: which ids each exporter emits

| exporter | ids emitted | read from |
|---|---|---|
| clean model `ours.sbml` (`clean_model/export/sbml.py`) | `chebi`, `kegg.compound`, `hmdb`, `pubchem.compound`, `cas`, `drugbank` as rdf `bqbiol:is` and `t2pw:id` | compound fields `chebi_id`, `kegg_id`, `hmdb_id`, `pubchem_cid`, `cas`, `drugbank_id`, `drugbank_mapped` (`OBJ_FIELDS` l.143, `FIELD_IDTYPE` l.132), plus `db_layer` items of those fields; all through `_Exporter.ids_for` (l.310) -> `_Ids.add` (l.166) |
| `json_to_sbml.build_sbml` | rdf `hmdb`, `kegg`, `chebi`, `pubchem`, `drugbank`, `uniprot` (`_rdf_xrefs_bqbiol_is`, l.762); species id token from `mapped_ids` (`sbml_species_id`, l.108); `pathwhiz:species_id` = PathBank compound id (`_register_compound`, l.382-398) | `mapped_ids` of the compound row; `pathbank_compound_id` / `pw_compound_id` of the row or its `mapping_meta` |

## 2. Change

- New `src/t2pw/pwml/compound_id_guards.py`: `compound_id_guard(row)` builds the same IR record the writer sees (`ir._entity_record`) and calls the writer's own `_short_name_only_pathbank_match` and the `kegg_pubchem_sids` the IR already derives, so the PWML and both SBMLs use one decision. `clean_compound_row(row)` returns a payload row without the refused ids.
- `writer.py`: the per-id-type "wrong ids of the refused rows" set comprehension is extracted to `_wrong_row_ids` (no behaviour change; PWML byte-identical, section 3).
- `clean_model/export/sbml.py`: `ids_for` passes the guard to `_Ids.add`, which skips a refused value (rdf and `t2pw:id`/`t2pw:inferred`) for compounds.
- `sbml/json_to_sbml.py`: compound rows are cleaned right after the payload copy. A refused row has no PathBank id, so its `pathwhiz:species_id` comes from a separate counter (29000+), the way the writer gives a refused record a local id after every other (no other compound's id moves).
- Test `tests/test_sbml_vis17_id_guards.py` (2 tests, fail at base): UMP (41234; CHEBI 17277, CID 440448) and farnesyl phosphate SID 135626581 absent from both outputs; GTP, serotonin, farnesyl phosphate's KEGG/ChEBI kept.

## 3. A/B (base `842375b7` vs head, replays, no network, no LLM; `scripts/ab17.sh`, `abdiff17.py`)

97-file corpus + 9 showcases: 106 PWML pairs, 322 SBML files (ours.sbml and json_to_sbml output of each).

| | result |
|---|---|
| PWML byte-identical | **106 / 106** (`ab/ab17_pwml.json`) |
| species and reaction counts, species and reaction names | equal in all 322 (0 mismatches) |
| annotations removed | **445**, every one an id the head PWML does not write for any compound (0 not refused) |
| annotations added / changed | 0 added; 0 changed except `pathwhiz:species_id` of the 11 refused compounds (json_to_sbml only, the wrong PathBank id replaced by a local id) |

Removed, by kind: PubChem CID 254 rdf (+136 `t2pw:id`; KEGG SIDs, incl. heme 3334, lactate 4615, plus the refused rows' CIDs), HMDB 10, ChEBI 10, CAS 6, and 11 wrong PathBank ids as `pathwhiz:species_id` (rdf and `t2pw:id` counted together in `ab17.json`). The VIS-15 expectation (about 27 SID references in the 6 showcases) holds: 28 rdf PubChem references removed from the showcases' ours.sbml (22 in json_to_sbml), plus UMP's CHEBI 17277 and CID 440448.

## 4. Open questions

1. json_to_sbml species ids (`m_<chebi>_<compartment>`) are built from `mapped_ids`; for a refused compound the token now comes from the next remaining id or a name hash, so that one species id changes (11 compounds). Option (a, done) accept; (b) keep the old token (keeps a wrong id inside an id string); cost of (b) about 5 lines.
2. `t2pw:conflict` / `t2pw:suggestion` / mapping candidate elements still carry a refused row's ids as provenance ("usage: not an identifier"); the exporters do not write them as identifiers. Remove them too? Cost: a second filter on `db_layer`, and the provenance of the refusal is lost.
3. json_to_sbml never wrote `cas` or `biocyc`; nothing to guard.

## 5. Dead ends

- First version let the refused row take the next counter id: it shifted `singlet oxygen` and another compound's id (36 added ids). Replaced by the separate counter (11 added).
- The A/B checker first matched removals by compound name; PathBank-renamed compounds (heme) looked unrefused. It now checks the id against every compound id the head PWML writes.

## 6. Gates (code `99f0705c`, head `08fb0ae7` = evidence commit, clean tree, `chain17`, BW_EXIT=0, 0 survivors)

Focused (new + VIS-13/15/16 + writer + clean-model SBML + render) 141 passed; process_normalizer (build_sbml) 49; SMOKE 511; golden seams 2 / 8 / 4 / 24; equivalence run 8 / app-vs-service 14 / default 6; vision 370 + 1 skip; web 85. No existing test or fixture edited; no pin moved. Log `evidence/VIS-17/logs/chain17.log`.

## Review verdict and merge (orchestrator, 2026-11-30)

- An independent ws-reviewer (opus) gave `cd8ba277` **APPROVE WITH NOTES** in one round.
- The reviewer re-ran the A/B from a `git archive` of `99f0705c` through the queue (BW_EXIT 0, 0 survivors). This closes F4: the implementer's A/B had run on an uncommitted tree.
  - PWML: 97/97 corpus files are byte-identical.
  - SBML: all 304 files match.
  - Removals: all 434 non-species-id removals were re-derived. 371 are KEGG SIDs and 63 are refused-row ids; none is an id the guard keeps.
  - Reverse check: no SID or refused-row id is left in any head SBML.
  - Integrity: 0 dangling species references, 0 duplicate species ids.
- Merged as `2061c993` = webserver/refactor `bad46d27` + `vis/sbml-id-guards` `cd8ba277`, with no conflicts.
  - `git diff 08fb0ae7 2061c993 -- . ':!docs'` is empty, so the merged code equals the tested tree: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370 + 1 skipped, web 85, BW_EXIT 0, 0 survivors.
- Reviewer notes (follow-ups, not blocking):
  - F1: `compound_id_guards._pathbank_id` re-implements the writer's `first_int` closure. It differs on edge inputs such as "41234.0" and 0. Fix: move `first_int` to module level and import it.
  - F2: the 29000+ local-id counter for refused compounds, like the existing 20000+ one, sits inside real PathBank compound-id space. This is a PO question.
  - F3: 116 of the 445 removals sit in corpus runs whose PWML export fails on both sides. The reviewer's guard re-derivation covers them.
  - F5: rows that shared only a refused id or SID are no longer merged by `_dedupe_entity_rows`. This is a correction, with 0 cases in the corpus.
  - F6: `layer_elems` provenance (`dbvalue`, `conflict`, `suggestion`, `candidate`) is not guarded. Open question 2 stands.
