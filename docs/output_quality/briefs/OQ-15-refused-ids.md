# OQ-15 (Sonnet, high effort): one guarded `_first_nonempty`; later steps honour refused ids

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Sources: OQ-14 review 2 (`C:/t/oq/OQ-14/docs/
output_quality/evidence/OQ-14/review-2.md` lines 58-79, read only) and `C:/t/vis-runs/status/OQ.md` section "Open
items found on the way".
Worktree `C:/t/oq/OQ-15`, branch `oq/OQ-15-refused-ids`, cut from `oq/integration` @ `6ca7a06f`.
Scratch `C:/t/vis-runs/scratch/oq/OQ-15/`.

All line numbers below are for `6ca7a06f`. (The review and OQ.md say `:821`; that was OQ-14's older base `7fc669f1`.)

## Defect

Three later steps ship an identifier that an earlier step did not confirm or explicitly refused:

1. The compound **artemisinin** ships PathBank id **40648**, which is *Dihydroartemisinin (DHA)*, stamped
   `legacy_pathwhiz_id_unverified`. The urea-cycle compound **Pi** ships **629**, *Pentacarboxylporphyrin I*, the same
   way. Both were the top candidate of a mapping that ended `ambiguous`, and neither candidate names the row.
2. A row whose ids were withheld into `mapping_meta.rejected_mapped_ids` still ships them (biotin `dethiobiotin`,
   urea-cycle `Water`, below).
3. The D-W12 final id fill can give a refused abbreviation a ChEBI id by a name lookup on that same abbreviation.

A wrong id is worse than none: the drawing merges and grounds nodes on ids, and the SBML states them.

## Cause (each item: verified, with file:line and data, or unverified, with what is missing)

1. **Verified (code and data).** `src/t2pw/pwml/compound_resolution.py:123-141` `_first_nonempty` reads four tiers:
   the row, `mapping_meta`, `mapped_ids`, then `mapping_meta.candidates[0]`, with no check on the last tier. Its copy
   in `src/t2pw/pwml/ir.py:373-395` got the VIS-18 guard in `80106dce` (2026-11-30, lines 388-391: a candidate with
   `pathbank_compound_id` is used only if `confirm_candidate(row, top)` accepts it). That commit did not touch
   `compound_resolution.py`. The unguarded copy has three callers, all before the freeze:
   - `compound_resolution.py:830` (`_db_id`, `:144-145`): the legacy-id branch `:830-848` stamps `db_status
     legacy_id_unverified`, `db_id`, `chosen_rule legacy_pathwhiz_id_unverified`, confidence at least 0.85;
   - `pwml/prefreeze_resolution.py:794` `_project_db_identity` (called at `:451`), which imports `_db_id` from
     `compound_resolution` (`:55-62`): it writes `pathwhiz_id` and `pathbank_compound_id` onto the row;
   - `compound_resolution.py:235` `_normalize_compound_external_ids` (hmdb, kegg, pubchem, pwc_id keys; candidates
     carry those only nested under `mapped_ids`, so in practice tier 4 yields only the PathBank id).
   Once the projection has written the id at tier 1, the guarded `ir.py` copy never reaches tier 4, so the VIS-18
   guard is bypassed for every exported row.
   Data, artemisinin `final_mapped.json` (lines 230-471): the row `artemisinin` has `resolution.status ambiguous`,
   `candidates[0]` = 40648 "Dihydroartemisinin (DHA)" (score 0.43), no PathBank id in `mapping_meta` or `mapped_ids`,
   and ends with the keys `db_status, db_id 40648, chosen_rule, pathwhiz_id 40648, pathbank_compound_id 40648` in that
   order: the legacy branch's keys, then the projection's (`fallback = dict(row)` keeps old keys in place, so these
   were all added there). Urea-cycle `Pi` (`final_mapped.json:7403-7590`): same shape, `db_id 629`, `confidence 0.85`
   added. Its candidate list also holds 1104 "Phosphate"; the fix must **not** pick it (no guess).
   I ran `compound_confirm.confirm_candidate(row, candidates[0])` on every `legacy_id_unverified` row of the four
   study runs (`C:/t/vis-runs/scratch/oq/OQ-15/brief/legacy_rows.py` and `.out`, run on `6ca7a06f` through
   `bounded_run.py`, 0 survivors; not committed). Only these two get `None`:
   artemisinin `artemisinin` 40648 and urea `Pi` 629. The seven other urea rows that ended `ambiguous` confirm their top
   candidate (ornithine 140, AMP 32, putrescine 1092, spermidine 971, spermine 970, aspartate 108872, CoA 1099) and must
   keep it. Every other legacy row (biotin 6, irinotecan 10, urea 13, artemisinin 3) takes its id from `mapping_meta`,
   not the candidate tier, so the guard does not touch it.
   Output effect, verified by reading: the drawing model keeps `db_id`, `pathwhiz_id`, `pathbank_compound_id` as ids
   (`vision/drawing_model.py:32,47`) and the merge grounds on `pathbank_compound_id` (`vision/payload.py:68`,
   `grounded_ids` :343). The SBML writes no PathBank compound id, but a `legacy_pathwhiz_id_unverified` match demotes
   the row's other ids to `bqbiol:isRelatedTo` (`clean_model/export/sbml.py:29,192`): the delivered
   `C:/t/vis-runs/out/final-1205b/artemisinin.sbml:89-90` shows artemisinin's correct CHEBI:182445 and KEGG C09538 as
   `isRelatedTo` for that reason. Not measured: whether 40648 merges or mislabels a node in the drawing.

2. **Verified (code and data), and wider than reported.** Nothing in `compound_resolution.py` reads
   `rejected_mapped_ids` except the class-term withholding (`:419-456`) and the C-078 veto `_restored_refused_namespaces`
   (`:596-613`), which only blocks a new DB match from writing a refused namespace. The legacy branch, the projection
   and the offline canonicalization (`_canonicalize_compound_offline`, `:268-342`, keyed on `_compound_external_ids`)
   never read it. Data:
   - biotin `final_mapped.json:2435-2830`, second `dethiobiotin` row: `rejected_mapped_ids` and
     `identity_admission.withheld` hold 1932 and 7 more ids (rule `identity_not_supported_by_source`: the paper spells
     it "dethibiotin"). The row still carries all 8 in `mapped_ids`, 1932 at top level and in
     `mapping_meta.pathbank_compound_id`, and ends `db_status legacy_id_unverified`, `db_id 1932`. Its lineage says
     **gap resolution** put the ids back ("gap resolution filled a missing identifier mapping for this compound from
     a db candidate"), before the legacy branch read them. Note `mapped_ids.chebi` is `"42280"` while the refusal says
     `"CHEBI:42280"`: compare normalized values. The first `dethiobiotin` row (`:1171-1471`) has no refusal and ships
     1932 too.
   - urea-cycle `Water` (`final_mapped.json:~7248-7400`): withheld 1420, C00001, CHEBI:15377 and 4 more
     (`identity_not_supported_by_source`); ships `chebi_id 15377`, `kegg_id C00001`, `pathbank_compound_id 1420`,
     `db_status matched_offline_name_index` with `chosen_rule legacy_pathwhiz_id_unverified`.
   - artemisinin `artemisinic alcohol` (`:2328-2440`): kegg C20307 withheld; gap resolution refilled it; the final row
     has no kegg but got `chebi_id 64783` from the D-W12 fill (`match_type exact_synonym`).
   In all three the refused ids look like the right molecule. See Open question 1 before you write any code for this.
   What OQ-14 writes (branch `oq/OQ-14-abbreviations`, `src/t2pw/mapping/map_ids.py` `_apply_full_name`, `reject()`):
   `mapping_meta.rejected_mapped_ids` as a flat dict, key = namespace as in `mapped_ids` (`pathbank_compound_id`, `hmdb`,
   `kegg`, `chebi`, `pubchem`, `cas`, `chemspider`, `drugbank`, ...), value = `str`, merged into any existing entries;
   it also pops `mapping_meta.pathbank_compound_id` when it equals the refused id, and records the reason in
   `mapping_meta.full_name.refused_candidate`. That is the same shape the name gate (`map_ids.py:7416-7467`), identity
   admission (`:11602-11611`, plus `mapping_meta.identity_admission.withheld` / `.details[].rule`) and the class-term
   withholding already write. Your reader takes that shape and normalizes keys through `_id_namespace` (`:592`).

3. **Verified by reading; the network part unverified.** `src/t2pw/service/final_payload.py:70-72` `_short_abbreviation`
   is `[A-Z]{2,5}` after removing spaces. `_plan` (`:166-225`, called only at `:252`) refuses a ChEBI `exact_synonym`
   hit only when that holds (`:181-195`), so "Pi", "Glu", "alpha-KG" pass. `_plan` never reads `mapping_meta`, and a
   refused row's id slots are empty, so `slot_filled` / `mapped_ids_filled` do not stop it. The fill runs before the
   pre-freeze resolver (`prefreeze_with_final_fill`, `:378-416`). Unverified: that ChEBI returns a hit for those names
   (it needs the network). Your test uses a stub fetcher, as `tests/test_final_payload_fill.py` does (`FakeFetcher`).

## Required behaviour

1. **One `_first_nonempty`.** The guarded version lives once in `compound_resolution.py` (ir.py imports
   compound_resolution, so the shared copy goes there) and `ir.py` imports it (and `_db_id`) instead of defining its
   own. `ir.py` behaviour is unchanged. All three pre-freeze callers above get the guard. An unconfirmed top candidate
   gives **no** id, and the legacy branch is then not taken for that row; it goes on to the resolver as any row
   without an id does. A confirmed top candidate behaves as today.
2. **A refused id never ships.** Before the legacy branch (beside `_withhold_class_identity`, same pattern), every id
   on a compound row whose normalized (namespace, value) is in that row's `mapping_meta.rejected_mapped_ids` comes off
   the row: top-level fields, `mapping_meta` scalars, `mapped_ids`, and a top candidate carrying a refused PathBank id
   is not used. Match on the value, not the whole namespace, so a different, unrefused id stays. The row keeps its
   name and is reported (in the resolution report, with the ids and why). Which refusals count is Open question 1.
   This one step covers every way a refused id came back upstream (gap resolution, enrichment, a leftover meta scalar)
   without touching those files.
3. **The fill gives no name-matched id to a refused row.** In `_plan`, a compound row that holds a refusal (as
   decided by Open question 1) gets no ChEBI id from an `exact_synonym` hit, with every cross-reference derived from
   that entry, exactly as the short-abbreviation rule does; and no fill may write a value that the row refused. Use
   a new refusal reason in the report. All-capitals abbreviations behave as today.
4. Never invent: a refused or unconfirmed id becomes no id with a reason, never another candidate.
5. The drawing and the SBML still come from one payload; check both.

## Check

- `tests/test_oq_15_refused_ids.py`, no database, no network, no LLM (`db_resolver=NO_DB_RESOLVER`, or the
  `PathBankDbResolver` monkeypatch of `test_compound_resolution_extraction.py:68-85`; stub fetcher for the fill):
  - `ir._first_nonempty is compound_resolution._first_nonempty`;
  - the artemisinin shape (name `artemisinin`, ambiguous, only `candidates[0]` = 40648 "Dihydroartemisinin (DHA)")
    through `resolve_compounds_prefreeze`: no `db_id`, no `pathwhiz_id` / `pathbank_compound_id`, not
    `legacy_id_unverified`; the urea `Pi` shape (top 629, 1104 second): no id, and not 1104;
  - a confirmed top candidate (ornithine 140 shape) keeps its id;
  - a refused id at each tier (top level, meta scalar, `mapped_ids` with `"42280"` vs refused `"CHEBI:42280"`, top
    candidate) never reaches the output row; an unrefused id on the same row stays;
  - `_plan`: a mixed-case refused row with an `exact_synonym` ChEBI item is refused with the new reason; the same row
    without a refusal is filled as today; an all-capitals case is unchanged.
  Build fixtures with `rejected_mapped_ids` set directly. They need nothing from OQ-14's diff, so they run on
  `6ca7a06f` alone.
- Existing tests, run before and after: `test_compound_resolution_extraction.py`, `test_vis18_accurate_fallback.py`,
  `test_c030_canonical_identity_fallback.py`, `test_c078_refusal_durable_through_resolution.py`,
  `test_prefreeze_compound_resolution.py`, `test_prefreeze_third_export_seam.py`, `test_c096_explicit_no_resolver.py`,
  `test_orch764_class_term_not_narrowed.py`, `test_compound_db_match_admission.py`, `test_final_payload_fill.py`,
  `test_final_payload_meta.py`, `test_final_payload_default_seam.py`, `test_oq_11_name_index.py`,
  `test_vis30_sbml_export.py`, then the per-merge suite (`suite2.sh`).
- **Expected existing-test edits** (RULES section 3; Open question 2): `test_compound_resolution_extraction.py:182-183`
  pins compound_resolution's exact import set and must gain `t2pw.mapping.compound_confirm`;
  `test_c078_refusal_durable_through_resolution.py:318-337` asserts that a row with a refused kegg still ships it in
  `mapped_ids` through the legacy branch (line 334), which is the old rule. Edit only those assertions; list old and new.
- Six tests fail on the unchanged base (OQ.md). Four are in `test_compound_resolution_extraction.py`. By reading (not
  run), only `test_leaf_helper_copies_are_source_identical_to_the_ir_originals` should clear: the golden-digest test is
  red from the VIS-18/19/22 drift and the two coverage tests from 23 unlisted legs. Run that file on base and tip
  and report each of the four. For the golden digests, A/B the sweep base vs tip and list every leg whose digest moves,
  old and new digest, and the row that moved it. A digest may move only where the reviewer confirms the move is this
  fix.
- **Study runs, before and after.** The check kit replays `final_mapped.json`, which is already past the pre-freeze
  step (40648 sits at tier 1), so the kit alone cannot show this fix. Write one script under your scratch dir that,
  for each of the four runs, rebuilds the pre-freeze compound rows (for a row with `chosen_rule
  legacy_pathwhiz_id_unverified` whose PathBank id is in neither `mapping_meta` nor `mapped_ids`, drop `db_status`,
  `db_id`, `chosen_rule`, `pathwhiz_id`, `pathbank_compound_id`; state the rule in the RESULT doc), then runs
  `resolve_compounds_prefreeze(..., db_resolver=NO_DB_RESOLVER)` with the base tree and with yours. List every
  compound whose id or status changes, with the reason and why the new id, or no id, is correct. Then run the kit on
  both replayed payloads (scratch run dirs and a runs-file) and `oq_compare.sh` them. Expected from my check, to
  confirm: artemisinin `artemisinin` and urea `Pi` lose their PathBank ids; nothing else changes from item 1; item 2
  changes depend on Open question 1. With a live DB the resolver would then look these two rows up by name; that is
  the live runs' (OQ-80) to show.

## Boundary

`src/t2pw/pwml/compound_resolution.py`, `src/t2pw/pwml/ir.py` (the shared helper import only: drop its own
`_first_nonempty`, `_db_id` and the then-unused `confirm_candidate` import), `src/t2pw/service/final_payload.py`
(`_plan` and what it calls for this rule only), `tests/test_oq_15_*.py`, plus the two existing-test assertions above
if Open question 2 allows them. No file of OQ-14's diff (`src/t2pw/mapping/map_ids.py`,
`tests/test_oq_14_abbreviations.py`) is touched. OQ-14 merges first; you rebase onto it and re-run your tests and the
study replay, which then also sees OQ-14's refusals. Callers of what changes, all inside or covered:
`prefreeze_resolution.py:55-62, 794` (imports `_db_id`, gets the guard with no edit); `ir.py` callers (unchanged
behaviour); `canonical_hash.py:116-190` mirrors the four tiers on purpose and is not changed. If the right fix needs
any other file, stop and write it up as an open question.

## Not yours (report only)

- Gap resolution re-adds withheld ids (`src/t2pw/curation/gap_resolver.py`; biotin `dethiobiotin`, artemisinic
  alcohol). Your pre-freeze step removes them from the output; stopping them at the source is a follow-up.
- Enrichment copies `candidates[0].short_name` onto any row (`src/t2pw/mapping/enrich_entities.py:1394-1400`):
  artemisinin carries 40648's short name "DHAMN", which the drawing model uses as an alias
  (`vision/drawing_model.py:112`). Open question 3.
- `confirm_candidate` can confirm circularly when the row's ids or synonyms were copied from the same record:
  `dihydroartemisinic acid` 977 "Dehydroascorbic acid" confirms by `id:kegg` (OQ-14's case). On irinotecan, `APC` ->
  7742 "Aminopropylcadaverine" (confirms by name) and `M4` -> 13079 "Muridienin 4" (`id:hmdb`) look wrong; they come
  from Stage-2 mapping, not the candidate tier. Not checked against the paper.
- Biotin `7-keto-8-aminopelargonic acid`: the name gate refused kegg C01092 ("8-Amino-7-oxononanoate", which is
  KAPA) for `no_shared_meaningful_token`. It ships unmapped, so the refusal is honoured; whether it was right is not
  this task's.
- Proteins: `rejected_mapped_ids` also exists on protein rows. This task covers compounds only.

## Open questions (the orchestrator answers 1 before dispatch and writes the answer here)

1. **Which refusals later steps honour.** On the four study runs every row whose refused ids come back is an
   identity-admission refusal `identity_not_supported_by_source` (the name was not found in the paper), and the ids
   look right (dethiobiotin 1932, Water 1420, artemisinic alcohol). OQ-14's refusals ("full name does not confirm"),
   the name gate, the class-term rule and the kind-conflict rule say the id is the wrong molecule.
   - (a) Honour every entry. Cost: on the study runs the second `dethiobiotin` row loses 1932 and 7 more ids, `Water`
     loses 1420 and 6 more, `artemisinic alcohol` loses CHEBI:64783 under item 3. No wrong id is gained.
   - (b) Honour every entry except ids that `mapping_meta.identity_admission.details[]` files only under
     `identity_not_supported_by_source`. Cost: one more read in the strip step and in `_plan`; the study runs keep those
     ids; every wrong-molecule refusal is honoured.
   Default if nothing is written here: (b), because RULES section 2 says no output may get worse.
2. **Two existing-test edits** outside `tests/test_oq_15_*.py` (listed under Check). They encode the old rule; RULES
   section 3 allows the edit when listed. Confirm, or name another way.
3. **The candidate's short name.** (a) Leave `short_name` to a follow-up in `enrich_entities.py` (cost: "DHAMN" stays
   on artemisinin as an alias). (b) In the strip step, also drop a `short_name` equal to an unused (unconfirmed or
   refused) candidate's short name (cost: a rule on a non-id field, inside the file boundary). Default (a).

**Answers** (answered by sub-orchestrator D, 2026-12-10, pending main-orchestrator confirmation):
1. (b): honour every refusal except ids that `mapping_meta.identity_admission.details[]` files only under
   `identity_not_supported_by_source`. Read the shape on real rows first; an id refused under several rules, one of which is a
   wrong-molecule rule, IS honoured.
2. Confirmed: edit only the two existing assertions, and only if the required behaviour really contradicts them; list old and
   new in the RESULT doc (if the c078 assertion no longer contradicts under answer 1, leave it alone).
3. (a): leave `short_name` to a follow-up; report it.

## Mechanics (binding, from RULES section 3)

- Commit code and tests first (one commit, explicit pathspec, message file, `git commit -F`). Then run tests on the
  committed clean tree only, through the queue (`C:/t/vis-runs/queue.sh`), with the command in a script file.
- Never `python -`, `python -c`, a heredoc into python, or `sed -i`. Scripts are files under your scratch dir.
- After starting a queued job, wait in the foreground with the Monitor tool until `BW_EXIT=` appears in its log.
  Never end your turn while a job waits for the lock or runs.
- Golden-seam test files are never edited. No LLM call, no network, no live DB in tests or replays.
- Docs (RESULT, evidence) in a separate commit. `git status --porcelain` clean of your files afterwards.

## Done when

- The code commit and the docs commit are on `oq/OQ-15-refused-ids`, the tree is clean, and Open questions 1-3 are
  answered or carried in the RESULT doc with their options and costs.
- `tests/test_oq_15_refused_ids.py` passes; each named existing test file passes or fails exactly as on the base, apart
  from the listed edits and the source-identity test that clears; the suite shows no new failure.
- `docs/output_quality/results/OQ-15.md` holds: the cause as you reproduced it; every compound id that changed on the
  four study runs with its reason; golden digests moved with old/new and the row; the two test edits with old and new
  assertions; what you tried that failed. Evidence under `docs/output_quality/evidence/OQ-15/`, no file named
  `*quarantine_report.json`.
