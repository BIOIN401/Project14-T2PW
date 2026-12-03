# VIS-30: served SBML exporter cleanup (S1 S2 S4 S5 S6)

Branch `vis/vis30-sbml-export` (from `vis/sbml-1203` = d84b1a2b). Served path: `generate._sbml` -> `build_from_payload` -> `export/sbml.py`.

## What changed, per rule
1. **Id confidence (S1).** `bqbiol:is` only when the row is confirmed by what it records and the id's match type is not `legacy_pathwhiz_id_unverified`. Compound: `db_status` in {`matched`, `matched_offline_name_index`}. Protein: `identity_status` (row, else `mapping_meta`) == `verified` (constant imported from `pipeline/entity_identity.py`). Every other id that would be `is` is written `bqbiol:isRelatedTo`, and its `t2pw:id qualifier` says so. Other qualifiers (EC isVersionOf, hasTaxon, isEncodedBy) unchanged. Compartment/reaction ids keep their qualifier unless legacy. `_Ids.valid` is unchanged (KGML reads it), a new `_Ids.related` set carries the demotion.
2. **hasPart (S2).** A complex species gets `bqbiol:hasPart` with the confirmed `is`-ids of its members. Unconfirmed members stay only in `t2pw:member`.
3. **Unused species (S2).** Only species a reaction/transport uses (reactant, product, modifier, transporter) are declared. The rest are in `model annotation / t2pw:unusedEntities` (count, `t2pw:entity name kind entityId hasSpecies unusedIn`, `t2pw:id` children; a dropped complex keeps its `t2pw:member` children), plus one notes line with the count. `t2pw:member` and `t2pw:interaction` carry an entity id only when that entity has a species; otherwise name only.
4. **Synonym compartments (S4).** Merged in the export only, with `render.display_family(name, None)`: `SYNONYM_FAMILY` plus the order-free `name_tokens` key (imported, not copied). First-seen name and id are kept, the notes list "Also written in the source as: ...". Species of one entity in merged compartments collapse. Names with no a-z0-9 token are never merged. **Deliberately not used:** `display_family`'s membrane branch (it strips leaflet words, which would join the cytoplasmic and periplasmic leaflet of a membrane: different places, and it would turn leaflet-flip transports into same-place moves).
5. **Metadata (S5).** `build_from_payload` falls back to `payload["final_payload_pathway"]` for title, pmid, pmcid, doi, authors, year, when the run meta lacks the field or only guessed the pmid. Label: record with `match_type == "paper"` or source "run input" -> `paper`; every database record (NCBI) -> `db`. `source` = "final_payload_pathway: <record source>". A pmid not all digits or a pmcid not `PMC\d+` is not carried (ent-item6 has a `pmc-id:...` value). Model name = title, PMCID only when no title. The key survives `build_big_payload` and the quarantine (9/9 titles reached the model name). PMID goes to `bqmodel:isDescribedBy` pubmed (existing path).
6. **run_dir (S5).** `serve._child` passes `run_dir=str(src)` to `generate(..., run_dir=None)` -> `_sbml` -> `build_from_payload(v, meta, run_dir)`. The SBML cache name gets `.<sha256 of removed_entity_report.json [:8]>` only for fmt sbml and only if the file exists; otherwise every key is unchanged. The PWML/KGML/SBGN keys and bytes do not depend on it. `generate.main` also passes the run dir.
7. **Units and SBO (S6).** Model `substanceUnits="mole" extentUnits="mole" timeUnits="second" volumeUnits="litre" areaUnits="u_metre2"` (one unitDefinition, metre^2). Compartments: `spatialDimensions` 2 for names with membrane/leaflet, else 3; no size, no initial amounts. SBO removed from `unspecified location` only.

## Numbers (before = `C:/t/vs-int`, after = `C:/t/vs-30`; libsbml 5.21.1 checkConsistency; evidence `docs/webserver/evidence/VIS-30/validation.json`)
errors / warnings / warnings excl. 80601 / species / compartments / bqbiol:is resources / unconfirmed under is / hasPart / unused listed:

| pathway | errors | warnings | excl 80601 | species | compartments | is resources | unconfirmed under is | hasPart | listed unused |
|---|---|---|---|---|---|---|---|---|---|
| menaquinone | 0 -> 0 | 122 -> 26 | 84 -> 3 | 38 -> 23 | 4 -> 3 | 49 -> 5 | 32 -> 0 | 7 | 7 |
| enterobactin | 0 -> 0 | 102 -> 26 | 72 -> 5 | 30 -> 21 | 6 -> 5 | 55 -> 2 | 46 -> 0 | 5 | 9 |
| lipid-a | 0 -> 0 | 281 -> 68 | 196 -> 8 | 85 -> 60 | 13 -> 8 | 82 -> 7 | 58 -> 0 | 11 | 23 |
| ceramide-sphingolipid | 0 -> 0 | 116 -> 35 | 82 -> 7 | 34 -> 28 | 7 -> 7 | 83 -> 11 | 66 -> 0 | 6 | 6 |
| chlorophyll | 0 -> 0 | 392 -> 71 | 268 -> 9 | 124 -> 62 | 10 -> 9 | 108 -> 0 | 68 -> 0 | 24 | 60 |
| coenzyme-a | 0 -> 0 | 146 -> 33 | 100 -> 4 | 46 -> 29 | 4 -> 4 | 84 -> 1 | 67 -> 0 | 15 | 17 |
| sour-taste | 0 -> 0 | 60 -> 20 | 46 -> 9 | 14 -> 11 | 9 -> 9 | 44 -> 1 | 41 -> 0 | 0 | 2 |
| furochromone | 0 -> 0 | 64 -> 22 | 44 -> 2 | 20 -> 20 | 2 -> 2 | 30 -> 6 | 24 -> 0 | 0 | 0 |
| ent-item6 | 0 -> 0 | 111 -> 29 | 78 -> 5 | 33 -> 24 | 6 -> 5 | 58 -> 2 | 49 -> 0 | 6 | 9 |

Targets: 0 errors yes (9/9); warnings excl. 80601 <= 10 yes (max 9); unconfirmed under is = 0 yes; model name = payload title 9/9. After warnings are only 80601 (one per species, no initial value; left on purpose) and 80501 (2-9 per file). Reactions+transports unchanged 9/9. Every species present before is still a species or listed under `t2pw:unusedEntities` (0 lost, 9/9). "Unconfirmed" is judged independently from the payload row (db_status / identity_status) and the id's matchType, not from the exporter's own flag. Run dirs: all 9 `replay.json` run dirs exist and have `removed_entity_report.json`; after used them (script `regen.py`, run_info.json in scratch).

Partial coverage note: the 80501 warnings were not investigated beyond their count (likely a modelling-practice id); no `isRelatedTo` parse warning appeared.

## No regression
`generate(..., "pwml")` bytes identical before/after 9/9; SBGN identical 9/9 (`formats_identical.json`). KGML differs 9/9 in exactly one place: the `<pathway title=...>` attribute now holds the paper title instead of the PMCID (KGML builds the same clean model, so rule 5 reaches it; KGML ids use `ids_for().valid`, which is unchanged). Diff checked on sour-taste (1 line) and lipid-a (4 lines of diff output).

## Tests
Log `C:/t/vis-runs/logs/sm-s/vis30-t3.log` (BW_EXIT=0 of the wrapper, survivors 0): 244 passed, 5 failed, 2 skipped over `test_vis30_sbml_export` (new, 8 tests), `test_clean_model_sbml`, `_builder`, `_kgml`, `_model`, `test_sbml_vis17_id_guards`, `test_vision_generate`, `test_vision_web`, `test_l7_estimate_compartments`, `test_vis18_accurate_fallback`, `test_vision_checks`. Earlier runs t1 (no lock, BW_EXIT=95) and t2 (9 failed, 3 fixed as below, 1 bug fixed in my code: an entity used without a placement was wrongly listed).

**The 5 failures are all `tests/test_vision_checks.py` and are caused by this change, outside the declared boundary:** `src/t2pw/vision/checks/consistency.py::parse_sbml` counts SBML species as the entities in the payload; heme ("only in an interaction") is no longer a species, so `entity_missing_in_sbml` fires, and `interaction_extra_in_kgml`/`unresolved_reference:sbml` follow. Fix needed there (not done, boundary): make `parse_sbml` also read `t2pw:unusedEntities` entities (and update `test_missing_entity_in_one_format_is_flagged`, which cuts a species that is now not present).

Existing assertions edited (all in `tests/test_clean_model_sbml.py`, same assertion kept, fixture adjusted to the new rules):
- `test_all_unknown_complex_...`: the two complexes were unused so they are no longer species; the test adds a reaction using them as catalysts.
- `test_drugbank_from_mapped_ids_...`: DrugX gets `db_status: matched` (bqbiol:is needs a confirmed row) and a reaction that uses it.
- `test_ensembl_protein_...`: EntX gets `identity_status = verified` (same reason).

## Dead ends
Using `display_family(name, "membrane")` for merging: rejected, it joins leaflets. `queue.sh ... pinned_pytest` directly is blocked by `guard.py` (it wants the literal `bounded_run.py`); `C:/t/vis-runs/focused_tree.sh` through queue.sh works. The research-platform docker container made the queue wait about an hour per job.

## Open questions
(a) **Is `matched_offline_name_index` confirmed?** I counted it as confirmed (the offline index matches by name, no live DB). If not: enterobactin (4 compounds), sour-taste (1), ent-item6 (2) lose their `is` on those compounds. Cost: a one-line constant change in `CONFIRMED_DB_STATUS`.
(b) **80601 (no initial value), 9/9 files, one per species.** Options: leave (honest: the paper states no amount; cost: validators keep a modelling-practice warning, 11-62 per file); or set `initialAmount=0` (silences it, but invents a quantity, contradicts "nothing is invented"); or hide species behind boundaryCondition (changes the model's meaning). I left it.
(c) **CoA `CHEBI:1146900`** (PathBank's own record for compound 1099; canonical ChEBI for CoA is 15346). The row is legacy, so the id is now `isRelatedTo`, no longer a false `is`; the id itself is mapping/PathBank data (PO). Options: leave; ask PathBank; or have the mapping layer prefer the ChEBI parent. Not checked online.
(d) Leaflet merge: should "cytoplasmic leaflet of X" and "periplasmic leaflet of X" ever merge with X? I kept them apart. Merging would cut lipid-a from 8 to about 5 compartments but loses the side of the membrane a flippase moves a lipid across.
(e) Uncovered synonyms remain (extracellular environment vs extracellular, plasma membrane vs cell membrane, synaptic vesicle vs vesicles): the tables do not contain them; adding them is a render.py change (outside this boundary).
(f) `test_vision_checks.py` / `consistency.py` need the follow-up above (who owns it).
