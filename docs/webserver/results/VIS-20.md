# VIS-20: the review view and the vision payload show no compound id the PWML refuses

Follow-up to VIS-18 (review finding F6; VIS-18 RESULT section 8 question 1, option (b)). Branch `vis/review-view-ids`
(worktree `C:/t/vis20`), cut from webserver/refactor `ef0c8c65` (includes VIS-18). Working files `C:/t/vis20-work/`.
Evidence `docs/webserver/evidence/VIS-20/`.

## 1. What changed (code commit `c25ed8ba`)

| file | change |
|---|---|
| `src/t2pw/app/reaction_evidence.py` | `_mapping` (the review view's id line) passes the entity through `compound_id_guards.clean_compound_row` before reading `_ID_FIELDS` (+5 lines) |
| `src/t2pw/vision/payload.py` | `grounded_ids` does the same, and also skips the refused PathBank keys in `mapped_ids` (`clean_compound_row` leaves those) (+8 / -1 lines) |
| `tests/test_vis20_review_view_ids.py` | new (4 tests) |

The guard is reused, not copied. Both calls are lazy imports (the pwml writer is not loaded until a reader runs). The
payload itself is unchanged: `pathbank_compound_id` 21430 is still on noreugenin's row; only the two readers drop it. The
guard runs on every row, not only compounds: a non-compound row has no PathBank compound id and no KEGG PubChem cross
references, so it comes back unchanged (A/B: 3444 rows, 0 ids added anywhere, and the only losses are compound rows).
Nothing under pipeline/, pwml/, mapping/, rag/, curation/, llm/prompts/ is touched. No fixture or pin moved (step 4: none).

## 2. Readers of the per-compound ids (step 1)

Outside `pwml/` and the SBML exporters, `grep pathbank_compound_id|pw_compound_id|pathwhiz_id|chebi_id|kegg_id|hmdb_id|pubchem_cid`:

| reader | what it does | user-facing? | action |
|---|---|---|---|
| `app/reaction_evidence.py:513` (`_mapping`, via `_ID_FIELDS` line 350) | prints `pathbank_compound_id=..., chebi_id=...` in the review page | yes | fixed |
| `vision/payload.py:68, 343` (`ID_FIELDS`, `grounded_ids`) | identity / merge index, hop edges, `bench.row_ids`/`gold_ids`, `checks/faithfulness.py:145` ("is the element in its database record"), `extend/__init__.py:86-89`, `extend/convert.py:160-269` | indirectly (faithfulness verdict, merge identity) | fixed once in `grounded_ids`, so every caller follows |
| `vision/checks/consistency.py:28` | alias table; parses the written PWML / SBML / SBGN files, not the payload | no | none needed |
| `vision/extend/convert.py:14-123`, `extend/pathbank.py:141` | build payload rows from an external PathBank pathway (inputs, not a display) | no | none |
| `render/structures.py:63` | takes a chebi / pubchem id argument; its callers are `render/pathbank.py`, fed from the PWML | no (PWML side) | none |
| `bench/eval_v2/reactions.py:399-588` | benchmark scoring against gold | no | none |
| `curation/gap_resolver.py`, `curation/interactive_curator.py:86` | curator tooling, writes/reads ids | no, and outside the boundary | none (see open question 2) |
| `mapping/*`, `pipeline/*`, `rag/synonyms.py`, `rag/tiers.py`, `schema.py` | producers / models of the ids | no | none |
| web templates and routes | no occurrence of any of these keys under `src/t2pw/web` | n/a | none |

No other user-facing reader exists. Rendered diagrams: `vision/diagram/*` reads none of these ids (grep), and the structure
pictures come from the PWML, which already refuses the id, so no rendered diagram changes.

## 3. Tests (step 2)

`tests/test_vis20_review_view_ids.py` (new capability; the first two fail on `ef0c8c65`, see
`logs/basefail.log`: 2 failed, 2 passed):
- noreugenin (21430, Isobiflorin): `_mapping` shows no `pathbank_compound_id` and no `21430`, still shows noreugenin's own `kegg_id=C20462`, `chebi_id=67375`.
- noreugenin: `grounded_ids` has no `21430` (top-level and `mapped_ids` copy), still has the KEGG and ChEBI ids; the input row is not modified.
- isochorismate 40741 (confirmed fallback): still shown in both readers.
- glucose with a stamped (matched) id: still shown in both readers.

Focused run (queue, BW_EXIT=0, 0 survivors, `logs/focused.log`): VIS-20 + VIS-18 + `test_reaction_evidence*.py` (3 files, the
committed-sample and AppTest ones) + `test_vision_payload.py` = **94 passed**.

## 4. A/B over the stored corpus and showcases (step 3)

`scripts/ab20.py` (queue, BW_EXIT=0, 0 survivors, `logs/ab20.log`, result `ab20.json`). Input: the 152 stored
`final_mapped.json` of the replay run list plus the 9 showcase `final_payload.json` = 161 payloads, 3444 entity rows. For
each row the readers' old output (base module text from `git show ef0c8c65:...`, saved as `base_re.py` / `base_payload.py`
in the work dir) is compared with the new.

PWML and SBML: **byte-identical by construction.** Neither the PWML writer, `clean_model`, nor `sbml/json_to_sbml` imports
`app.reaction_evidence` or `vision.payload` (grep: comments only), so no PWML or SBML byte can change; no replay was
needed or run. (The PWML files used below are VIS-18 head PWMLs, `C:/t/vis18-work/ab/replay/c18head`.)

| reader | rows changed | ids that disappear | appear |
|---|---|---|---|
| review view (`_mapping`) | 40 rows, 25 payloads | 48: 40 `pathbank_compound_id`, 4 `hmdb_id`, 4 `chebi_id` | 0 |
| vision `grounded_ids` | 137 rows, 88 payloads | 172: 115 pubchem (KEGG SUBSTANCE ids written as CIDs), 40 PathBank, 4 each hmdb / chebi / cas / chemspider, 1 biocyc | 0 |

Check against the PWML the writer produced for the same run (value absent from that compound's PWML tag): 122 of the 172
vision ids have a PWML for their payload (the review-view ids are a subset of them or have none); the other 50 belong to
the 55 payloads whose PWML was not written (export stopped), so for those the guard (the writer's own decision functions)
is the only evidence. **121 of the 122 checked are not in the PWML. 1 is**: see open question 1 (strictosidine). Every
other lost id is a short-name or unconfirmed-fallback PathBank id (noreugenin 21430, `MK` 15980, `Pi` 629 with its HMDB,
`SAM` 14804 with its ChEBI / HMDB, `UMP` 41234 with its ChEBI, `alpha-KG` 6344 with its HMDB, `OSB` 1111, `compound 2`
12406, `tubercidin` 41481, ...) or a SID-as-CID PubChem id. 26 rows (19 names) lose every grounding id in the vision
payload (they carried only a refused id): `CDG, DMK, MK, Mg2, OSB, Pi, SAM, UMP, alanine, anhydrovinblastine, cardiolipin,
diosgenin, intermediate II, menaquinone (MK), moringin, noreugenin, strictosidine, tubercidin, alpha-KG`; for them
`checks/faithfulness.py` no longer counts an id as database grounding (intended: the id was wrong).

## 5. Gates (step 5)

`suite2.sh C:/t/vis20 vis20` through the queue, clean tree (STATUS empty), HEAD `049df72f` (code `c25ed8ba` + the first docs
commit), **BW_EXIT=0, FINAL SURVIVING COUNT 0** (`logs/suite2.log`, `logs/suite2.json`):

| suite | result |
|---|---|
| SMOKE | 511 passed |
| golden seams (batch / c011 / stage8 / quarantine) | 2 / 8 / 4 / 24 passed |
| equivalence (run_pathway / app-vs-service / default path), each alone | 8 / 14 / 6 passed |
| vision | 370 passed, 1 skipped |
| web | 85 passed |
| focused (VIS-20, VIS-18, reaction_evidence x3, vision_payload) | 94 passed |

No test or fixture was edited. The first suite2 submission asked the queue for 6 GB free RAM (brief floor is 4), waited on
RAM, and was ended by its own PID before it started anything; it was resubmitted with 4 GB.

## 6. What failed, dead ends

- First version gated the guard call on the row carrying a PathBank id; that left the 15 SID-as-CID PubChem ids of rows
  with no PathBank id visible in the vision payload while the PWML drops them. Removed the gate (guard on every row, A/B
  shows no loss outside compound rows).
- `clean_compound_row` removes the top-level and `mapping_meta` PathBank keys but not `mapped_ids["pathbank_compound_id"]`
  (it lives in `pwml/`, import only), so `grounded_ids` skips those keys itself when the row is flagged refused.
- Rule slip: the first run of the 4 new tests (0.9 s) was a direct pytest call, not through the queue. Everything after
  went through `queue.sh`.

## 7. Open questions (product owner)

1. **One id the readers hide but the PWML writes (strictosidine, 96935, corpus run 119).** The stored `final_mapped.json`
   has the id as an unconfirmed fallback with no KEGG / ChEBI on the row, so the guard refuses it. The export then runs the
   final id fill, which adds the KEGG and ChEBI ids that agree with PathBank, the candidate is confirmed (VIS-18 "ids
   agree"), and the PWML writes 96935. So the review page shows no id for a compound whose PWML has one: the safe direction
   (never a wrong id) but the two still disagree for compounds the fill rescues. 1 of 40 refused PathBank ids in 161
   payloads. Options: (a) leave it (done): under-shows by at most the rescued ids. Cost: none. (b) have the reader run the
   same fill before guarding: needs the fill cache and network-free fetchers in a presentation module; larger, outside the
   boundary. (c) store the filled ids on the payload (a pipeline change; no). Recommendation: (a).
2. **Curator tooling reads the unconfirmed id** (`curation/gap_resolver.py:930,1214,2192`, `curation/interactive_curator.py:86`):
   not user-facing and outside this boundary, so untouched. If the curator ever shows or reuses `pathbank_compound_id` from
   a stored payload it can repeat the noreugenin case. Options: leave; or guard it the same way (a few lines in `curation/`,
   needs a boundary decision). Recommendation: leave until the curator is exposed on the web.
3. **VIS-18 question 1 option (c)** (stop the payload from holding the unconfirmed id at all) is still open and unchanged by
   this task; with it, both readers would need no guard.


## Review verdict and merge (orchestrator, 2026-12-01)

- Review (ws-reviewer sonnet/high, head `0a581619`, code `c25ed8ba`): **APPROVE WITH NOTES**, no blocking finding. Review copy `C:/t/rev-vis20-out/REVIEW.md`. Notes:
  - F1: once a row is flagged refused, `grounded_ids` hides every PathBank key in `mapped_ids`, not only the one the guard tested; no such case in the A/B; same treatment as `clean_compound_row` gives the top-level keys. A comment would do.
  - F2: strictosidine 96935 (corpus/119) is hidden by both readers though the PWML writes it (under-show, never a wrong id); option (a) accepted; the PO should know.
  - F3: 137 rows give fewer ids to the faithfulness check, merge identity and bench; 26 lose all grounding; vision verdicts only, not PWML.
  - F4: function-local imports and per-call IR record are fine.
- **Merged** as `9bd7f277` (`--no-ff` of `0a581619` onto `49345d57`). Merge code equals the tested tree `049df72f` (non-docs diff empty), so suite2 stands: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1, web 85, BW_EXIT 0, 0 survivors.
- Local server redeployed (`deploy/local` `cec068c9`), jobs idle first.

## Post-merge review notes (added by VIS-21)

- F4: 26 rows lose all their vision grounding ids. Besides faithfulness, this removes them as hop edges
  (`payload.py` `_Index.edge` -> `compute_hops`) and as extension seeds (`extend/__init__.py`), so an extension element
  reachable only through such a row gets hop `None` and no hop link. The PWML is not affected.
- F5: the "focused 94 passed" row in section 5 comes from the separate focused run (`logs/focused.log`, BW_EXIT 0), not
  from `suite2.log`.
