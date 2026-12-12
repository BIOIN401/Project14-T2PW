# OQ-18 (Sonnet, high effort): a ChEBI id ships only if ChEBI agrees with the compound

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Sources: group E's finding (irinotecan 105985, SN-38
161315) and the investigation in this brief (scratch `C:/t/vis-runs/scratch/oq/OQ-18/`, evidence under
`docs/output_quality/evidence/OQ-18/`).
Worktree `C:/t/oq/OQ-18` (to be cut again from `oq/integration` at its then head), branch `oq/OQ-18-chebi-crosscheck`.
Scratch `C:/t/vis-runs/scratch/oq/OQ-18/`. All line numbers are for `d328b6d8`.

## Defect

A wrong ChEBI id is shipped as the compound's identity: in the payload row (`chebi_id`, `mapped_ids.chebi`), in the
drawing model (it grounds nodes on ids) and in the SBML (`rdf:li .../chebi/CHEBI:105985`). Nothing in the pipeline asks
ChEBI whether the id belongs to the compound.

- irinotecan: `CHEBI:105985` is 1-[3-[4-(2-chloro-5-methoxyphenyl)-1-piperazinyl]propyl]-3-(4-methylphenyl)urea
  (C22H29ClN4O2). Irinotecan is `CHEBI:80630` (C33H38N4O6).
- SN-38: `CHEBI:161315` is Cys-Glu-Gly. SN-38 is `CHEBI:8988`.
- Coenzyme A: `CHEBI:1146900` does not exist in ChEBI (HTTP 404). It ships in the showcase `coenzyme-a` SBML four times
  (`ours.sbml:164,174`, as `bqbiol:is`) and the real coenzyme A (`CHEBI:15346`) is nowhere in it.

## Cause (each item: verified, with file:line and data, or unverified, with what is missing)

1. **Where the id enters. Verified (database, code and data).** It enters from the PathBank compound row, not from our
   mapping code. I read the rows with SELECT through `PathBankDbResolver._query` (script `db.py`, output `db.out`):
   `compounds.id 9230 Irinotecan chebi_id 105985 kegg_id C16641`; `compounds.id 40474 SN-38 chebi_id 161315 kegg_id C11173`;
   `compounds.id 1099 Coenzyme A chebi_id 1146900`. The KEGG and HMDB ids on those rows are right; only the `chebi_id`
   column is wrong. Then, copied unchanged:
   - `mapping/map_ids.py:1109-1149` `_compound_result_from_row` builds `candidate.mapped_ids.chebi = "CHEBI:<column>"`
     (the same at `:1722`, `:2809`); no check.
   - the row gets `mapped_ids.chebi` and `mapping_meta.candidates[0].mapped_ids.chebi` (irinotecan
     `final_mapped.json:292-308, 319-328`);
   - `pwml/compound_resolution.py:226-233` `_normalize_compound_external_ids` promotes `mapped_ids.chebi` to the row's
     top-level `chebi_id` (`final_mapped.json:519`);
   - the clean model reads `chebi_id` (`clean_model/model.py:260`), and `clean_model/export/sbml.py:120,140,150` writes
     it as an identifiers.org link (demoted from `bqbiol:is` to `bqbiol:isRelatedTo` for a
     `legacy_pathwhiz_id_unverified` match, `:192`, but still written: delivered
     `C:/t/vis-runs/out/final-1205b/irinotecan.sbml:287,298`; SN-38 `:113`);
   - the drawing reads `chebi_id` (`vision/payload.py:67`, `vision/drawing_model.py:32,55,135`).
   Of 138 compound rows with a ChEBI id on the 13 pathways, 116 ship exactly the id of their PathBank row's `chebi_id`
   column; 10 have no PathBank row in the payload; 12 carry a ChEBI id the PathBank row does not have (the D-W12 name fill
   or an older fill; none is a drop under the rule below; `MK` 6619 = "MK 571" is wrong and is flagged). So the wrong ids
   are wrong in PathBank itself.
2. **Why nothing catches it. Verified (code and data).** (a) `service/final_payload.py` `_plan` (`:166-241`) only
   judges ids the fill is about to WRITE into an empty slot. (b) The fill already fetches the ChEBI record of every
   id a row holds (`clean_model/fill/fill.py:179-183`, `chebi_compound` in `fill/sources.py:87-119`), but uses it only
   for formula, InChIKey, SMILES and cross-reference slots (`_chebi_details`, `:151-165`): it never compares the ChEBI
   name or formula with the compound. (c) The Stage-2 enrichment calls a ChEBI endpoint that is dead
   (`mapping/enrich_entities.py:617`, `webservices/chebi/2.0/test/getCompleteEntity`, HTTP 500): all 14 `"status": "error"`
   entries in the irinotecan `final_mapped.json` are ChEBI/HMDB lookups that failed, so `enrichment.compound.chebi`
   never confirmed or refuted an id. (d) VIS-18 `mapping/compound_confirm.py` confirms a PathBank candidate by
   name, id, InChIKey; it never checks the candidate's ChEBI id.
3. **The data to check it with is already in hand. Verified.** KEGG's own record, fetched by the enrichment, says
   `cross_references.chebi_id`: irinotecan row `final_mapped.json:458-462` says `80630` (the DB column says 105985);
   SN-38 says `8988`; coenzyme A says `15346`. ChEBI `80630` lists KEGG `C16641` and HMDB `HMDB0014900`; ChEBI `105985`
   and `161315` list no cross-reference at all.

## Measurement (how many ids are wrong the same way)

Inputs: the four study runs' `final_mapped.json` and the nine showcase `final_payload.json` (`C:/t/vis-pw12-work/show/
d1203/*/`, `item6/d1203/ent-item6/`): **138 compound rows, 141 distinct (row, ChEBI id) pairs, 133 distinct ids**. Every
id was fetched from ChEBI (`chebi_compound`, read-only GET, `collect.py`; eight ids were also fetched by hand,
`probe.py` / `probe.out`). The proposed rule below was evaluated offline on those answers (`analyze2.py`, `analyze2.out`):

| result | pairs | which |
|---|---|---|
| keep | 121 | a ChEBI name or synonym equals a name the PAPER gave the compound |
| **drop: contradicted** | **2** | irinotecan 105985, SN-38 161315 (irinotecan run; both shipped) |
| **drop: not in ChEBI** | **3** | `1146900` on `CoA` (urea_cycle, candidate tier only, not shipped), `CoA-SH` and `coenzyme A` (showcase coenzyme-a, shipped) |
| keep with a flag | 15 | consistent with the PathBank record (its names, formula or the KEGG cross-reference) but not with the paper's name |

Biotin and artemisinin have no drop; of the nine showcase pathways only coenzyme-a has one. Three tiers have a trap that
the first version of this analysis fell into, so the rule is built around it: **the record's own synonyms, formula and
KEGG cross-reference all come from the same PathBank row, so they cannot prove the row is the right compound.** They can
only show the ChEBI id is consistent with the row (which is what catches 105985 and 161315: nothing about the row agrees
with them). Only a name the paper gave settles "keep".
The 15 flags are a review list, nothing is removed for them. They are not ChEBI errors: ChEBI agrees with the row, and the row
may be the wrong compound. The clearly wrong ones:
- artemisinin `dihydroartemisinic acid` -> `17242` = **dehydroascorbic acid** (C6H6O6), PathBank row 977, delivered
  `artemisinin.sbml:339,349`. The task statement says DHAA 17242 is correct: it is correct for dehydroascorbic acid only. In
  that paper DHAA is dihydroartemisinic acid, so this is OQ-14's wrong-molecule case surviving as a ChEBI id. A name check
  against the row's own synonyms passes it, because gap resolution added "Dehydroascorbic acid" to the row's synonyms.
- menaquinone `MK` -> `6619` = **MK 571** (a leukotriene antagonist, C26H27ClN2O3S2); the row's formula and KEGG
  cross-reference are MK-571's too, so formula and KEGG agree with the wrong id.
- lipid-a `UMP` -> `17277` = UDP-N-acetylmuramoyl-pentapeptide (C40H65N9O26P2), PathBank row 41234 (an abbreviation hitting a
  short name). Not in the delivered SBML (the writer's VIS-13/16 guard holds it back), but in the payload.
- ceramide `fatty acid` -> 15756 (hexadecanoic acid, a class name given one member), lipid-a `2,3-diacylglucosamine` ->
  16942 (lipid X), irinotecan `APC` -> 64860 (aminopropylcadaverine; OQ-15 already doubted it).
Probably right but unconfirmed by the paper's own name: `Mg-Proto IX` 60492, `alpha-ketopantoate` 11561, `Kdo` 85986,
`UDP-Glc` 167608, `artemisinin` 182445, `phytyl pyrophosphate` 75837, `7,8-diaminopelargonic acid` 17830,
`myristoyl-ACP` 50651, `lauroyl-lipid A` 61524.

Not measured: the other ~100k PathBank compound rows. Whether more of them carry a wrong `chebi_id` is unknown; the rule
catches it row by row at run time, so this is not needed for the fix. A one-time audit of the column is a possible
follow-up (about 100k ChEBI requests; cost and a PathBank correction request are the product owner's call).

## Required behaviour

A new payload stage, registered in `final_payload_stages.STAGES` BEFORE `reaction_anchoring` (so Rhea anchoring never
matches a participant on a wrong id). `fn(payload, ctx) -> report` per the stage contract in that module's docstring.
Why a stage and not `_plan`: it runs live (after the fill and before the pre-freeze resolver) and on a saved
`final_mapped.json` (replay, the check kit), uses the one budgeted fetcher and the cache, fails open per stage, and
every later reader (drawing, SBML, PWML) reads the result. Why not Stage 2: no network budget or cache there.

1. **The check.** For every row in `entities.compounds` that holds a ChEBI id (top-level `chebi_id`,
   `mapped_ids.chebi`; the candidate tier alone is not shipped and is cleaned, not judged), fetch the ChEBI record
   (`clean_model.fill.sources.chebi_compound`, through the ctx fetcher and cache, once per distinct id) and decide:
   - **keep** when a ChEBI name, ascii name or synonym equals a PAPER name of the row: row `name`,
     `mapping_meta.query.name` / `.full_name`, and synonyms the database did not supply (not equal to a candidate's
     name, `resolved_name` or `enrichment.compound.primary_name`). Nothing else gives a plain keep.
   - **keep with flag `chebi_not_confirmed_by_paper_name`** when no paper name agrees but the id is consistent with the
     row's own record: any ChEBI name equals any name the row carries (the database's own), OR the formula agrees, OR
     the KEGG record's ChEBI cross-reference (`enrichment.compound.kegg.cross_references.chebi_id`) equals the id.
     Reported, nothing removed; the flag lists which of the three held.
   - **drop** when the record exists and NOTHING agrees: no name of any kind, formula differs or is absent, and KEGG's
     cross-reference is absent or names another id (irinotecan 105985, SN-38 161315).
   - **drop with reason `chebi_id_not_in_chebi`** when ChEBI answers 404 (definitive: the id does not exist).
   - **unreachable** (fetcher refused or `FetchError`, no cached answer): see the default under Open question 1.
2. **Name agreement.** Reuse `mapping/compound_confirm.py` (`name_variants`, `name_forms`, `_forms_match`, which already
   spell Greek letters, split "long name (ABBR)", handle one-sided stereo descriptors and acid/-ate). Before comparing, a
   ChEBI name gets: HTML unescaped and tags removed (ChEBI returns `<em>N</em>`, `<small>L</small>`, `<sub>`), a trailing
   charge `(2-)` / `(4\u2212)` removed, and a leading multi-descriptor stereo group `(2S,4R)-` removed
   (so `ketoconazole` agrees with `(2S,4R)-ketoconazole`). Do not write a second normaliser.
3. **Formula agreement.** Row formula (`enrichment.compound.formula`, or the KEGG `formula`) against ChEBI `formula`:
   element counts equal **ignoring hydrogen and charge**, so a protonation form agrees (Kdo 85986 C8H13O8 against
   C8H14O8). Counts alone are weak (isomers) and the formula comes from the same PathBank/KEGG record as the id, so
   formula (like KEGG's cross-reference) only moves a row from drop to flag, never to a plain keep (`MK` 6619 "MK 571" agrees
   by formula and KEGG with a wrong id).
4. **A drop** removes the id everywhere the row carries it: write `mapping_meta.rejected_mapped_ids["chebi"] = <id>` and
   then call `compound_resolution._withhold_refused_identity(row)` (OQ-15; it strips top-level `chebi_id`,
   `mapped_ids.chebi`, `mapping_meta` scalars and the top candidate's `chebi`, matching on value, so a different
   unrefused id stays). Also check and, if present, remove `db_row.chebi_id` and the matching `provenance_lineage[].sources`
   entry (`source_type: chebi`). The PathBank id, name, KEGG, HMDB, PubChem, CAS, DrugBank stay. Because the id is now in
   `rejected_mapped_ids`, the later D-W12 fill (`_plan`, `refused_id_value`) and the live pre-freeze resolver (C-078
   `_restored_refused_namespaces`) cannot put it back. Never replace it with another id (see Open question 2).
5. **Report channel.** Three places, all deterministic:
   - the stage report (`output_stages.chebi_crosscheck`, written to `final_payload_fill_report.json`): counts by verdict, and
     one entry per non-keep: `{entity, pathbank_compound_id, chebi_id, verdict, reason, chebi_name, chebi_formula,
     row_formula, kegg_chebi_id, action}`;
   - on the row, `mapping_meta.chebi_crosscheck = {id, verdict, reason, chebi_name}` for a drop or a flag;
   - the row's `rejected_mapped_ids.chebi` (so the existing refusal readers honour it). The ids are NOT shown in the
     drawing; the SBML simply no longer carries the dropped id. A dropped id is never silent.
6. **Idempotent and fail open.** A second pass finds no id on a dropped row and changes nothing; a replay of a saved
   `final_mapped.json` (already past the resolver) gives the same result as the live run. A raising stage is rolled back
   by the stage seam. No LLM call. No DB access (SELECT or otherwise) in the stage.
7. **The drawing and the SBML still come from one payload; check both** on the four study pathways (below).

## Boundary

`src/t2pw/service/final_payload_chebi_check.py` (new: the rule and the stage), `src/t2pw/service/final_payload_stages.py`
(one import and one registration line before `reaction_anchoring`, plus its docstring line),
`tests/test_oq_18_chebi_crosscheck.py` (new). Read-only reuse of `mapping/compound_confirm.py`,
`pwml/compound_resolution.py` (`_withhold_refused_identity`, `_refused_value`, `_id_namespace`),
`clean_model/fill/sources.py`, `clean_model/fill/cache.py`. **No change** to `map_ids.py`, `enrich_entities.py`,
`fill.py`, `final_payload.py`, `sbml.py`, the renderer, or PathBank. If the right fix needs any other file, stop and write
it up as an open question.
Callers (all covered, none edited): the live seam `final_payload.maybe_apply_final_id_fill` (stage hook, `:358-374`);
the replay of a saved run (`apply_output_stages`, the kit); both exporters and the drawing read the changed payload.
Expected existing-test edits (RULES section 3): any test that reaches `maybe_apply_final_id_fill` with a `FakeFetcher`
that has no ChEBI route answers 404 for every id, so the new stage would drop that test's id. Find them by running
`test_final_payload_*`, `test_l6/l7/l8_*`, `test_oq_02_*`, `test_oq_40_*`; first try to give the fixture a ChEBI route
or `monkeypatch.setattr(final_payload_stages, "STAGES", [...])` as those files already do; edit an assertion only where
the required behaviour contradicts it, and list each edit old and new in the RESULT doc.

## Check

- `tests/test_oq_18_chebi_crosscheck.py`, no database, no network, no LLM: `clean_model_fill_fakes.FakeFetcher` + `chebi()`
  (`tests/clean_model_fill_fakes.py:8,48`), or a stub with a `get_json` that returns ChEBI-shaped dicts, plus
  `fps.apply_output_stages` / `fp.prefreeze_with_final_fill` for the live seam. Both sides of every rule:
  - the two known wrong ids: irinotecan row with `chebi_id 105985` and ChEBI `105985` = the urea (formula C22H29ClN4O2),
    KEGG xref 80630: dropped everywhere (top-level, `mapped_ids`, candidate, meta), reported with reason, PathBank id and
    KEGG/HMDB kept; SN-38 `161315` = Cys-Glu-Gly likewise;
  - the right ids are kept: irinotecan `80630`, SN-38 `8988`, coenzyme A `15346` (paper name `coenzyme A` equals the ChEBI
    name); and the tiers one by one: paper name (plain keep), record-consistent by DB name only / formula only
    (Kdo-style one-hydrogen difference) / KEGG xref only (each a flag, no drop), HTML-tagged ChEBI name, charged
    name, stereo-prefixed name (`ketoconazole` against `(2S,4R)-ketoconazole`);
  - the DHAA case, decided by the paper-name rule: row `dihydroartemisinic acid` (synonym `Dehydroascorbic acid` added by the
    database), ChEBI `17242` = dehydroascorbic acid: **kept, flagged** `chebi_not_confirmed_by_paper_name`, NOT dropped,
    NOT silently kept. A row whose paper name IS dehydroascorbic acid with `17242` is kept without a flag. The `MK` /
    "MK 571" case (name, formula and KEGG all agree with the wrong id) is likewise kept, flagged;
  - `1146900`, ChEBI 404: dropped with `chebi_id_not_in_chebi`;
  - unreachable: `FetchError` / refused budget / no route and no cache: the default of Open question 1, reported as
    `chebi_unchecked`, and a following run that has the cache gives the verdict (no stale result);
  - a different unrefused id on the same row (the KEGG id) survives a chebi drop; two rows with the same wrong id are
    each handled; a row with no ChEBI id is untouched; protein rows are untouched;
  - idempotence: `non_idempotent_stages(payload, ctx)` is empty; a second pass equals the first; replay on a payload
    already past the resolver equals the live result;
  - the live order: after the stage, `prefreeze_with_final_fill` with a stub fetcher that would give the fill the same
    wrong id by name leaves it out (`refused_id_value`).
- Existing tests, run before and after: `test_oq_02_stage_seam.py`, `test_oq_40_rhea_anchoring.py`,
  `test_final_payload_fill.py`, `test_final_payload_default_seam.py`, `test_final_payload_meta.py`,
  `test_final_payload_fix1.py`, `test_final_payload_fix2.py`, `test_l6_merge_compartments.py`,
  `test_l7_estimate_compartments.py`, `test_l8_evidence_checks.py`, `test_oq_15_refused_ids.py`,
  `test_vis30_sbml_export.py`, `test_vis18_accurate_fallback.py`, then the per-merge suite (`suite2.sh`).
  Run them through the queue as script files per `docs/output_quality/briefs/TEST-RUN.md`, waited for in the foreground.
- **Study runs, before and after, and the no-output-gets-worse check.** Replay each of the four `final_mapped.json` through
  the stage (the kit replays saved payloads; write one script under your scratch dir if the kit cannot run one stage) with
  a replay fetcher that answers from the committed answers `docs/output_quality/evidence/OQ-18/chebi_cache.json` (the 133
  ChEBI answers I fetched; so the check needs no network) and, once, with the live ChEBI service (read-only GET, no project
  details sent). Then run the kit on the before and after payloads and `oq_compare.sh` them. List **every compound whose
  `chebi_id` changed**, with verdict, reason, ChEBI name and formula, and why the result is correct. Expected, to confirm:
  irinotecan loses 105985 and 161315 (the SBML then holds no `CHEBI:` link for those two; their KEGG and HMDB links stay),
  nothing else on biotin, urea_cycle (its candidate-tier `1146900` is cleaned, not shipped), artemisinin changes
  (artemisinin's `17242` stays, flagged); on the nine showcase payloads only `CoA-SH` and `coenzyme A` lose `1146900`
  (the SBML then has no `CHEBI:1146900`). 15 flags in all. Any other changed id is a defect in the rule: stop and report.
  Note in the RESULT doc that irinotecan's SBML ChEBI coverage goes down (2 fewer links) while its wrong links go to
  zero; the kit's id-coverage numbers will show that, and it is intended unless Open question 2 is answered (b).
- `git status --porcelain` clean of your files; evidence has no file named `*quarantine_report.json`.

## Not yours (report only)

- The wrong PathBank `chebi_id` column values themselves (9230, 40474, 1099): a correction request to PathBank, product
  owner's call. The ids this brief found are listed above.
- `dihydroartemisinic acid` -> PathBank 977 (dehydroascorbic acid), `UMP` -> 41234, `MK` -> 15980 (MK-571 chain), and the
  class-name rows `fatty acid`, `APC` are wrong compounds; identity confirmation is OQ-14/OQ-15's lane
  (`confirm_candidate` confirms 977 circularly by `id:kegg`). Report them.
- The dead ChEBI endpoint `webservices/chebi/2.0/test/getCompleteEntity` in `enrich_entities.py:617` (and `getLiteEntity` in
  `map_ids.py:5522`, `stoich/agent.py:128`): every Stage-2 ChEBI enrichment fails with HTTP 500. The current API is
  `chebi/backend/api/public/compound/<n>/` (used by `clean_model/fill/sources.py`). Not changed here.
- `final_payload.py` module docstring says "an existing id is never touched"; after this task the stage touches a
  contradicted id. Docstring update is part of the stage's own docstring, not an edit of that file.

## Open questions (answer before dispatch; defaults stated)

1. **ChEBI unreachable (network down, budget spent, no cache): keep or drop?** (a) Keep, flag `chebi_unchecked`.
   Cost: a wrong id survives a run with no network (the web server, `T2PW_FINAL_PAYLOAD_BUDGET_S=0`), but output never
   depends on whether ChEBI answered, and a re-run with the cache fills the verdict. (b) Drop. Cost: a network blip
   removes ~130 correct ids and the same input gives different output twice. **Default (a)** (RULES: no output may get
   worse; a labelled gap is correct, a nondeterministic loss is not). A 404 is not "unreachable": it is a verdict.
2. **After a drop, may the stage put back the id the KEGG record names?** The enrichment's KEGG record already says
   irinotecan = 80630, SN-38 = 8988, coenzyme A = 15346, and ChEBI confirms each by name and formula (`probe.out`). (a)
   Never replace; the compound ends with no ChEBI id (the report lists the KEGG-named id as a suggestion). (b) Replace
   only when that id passes the same rule, label `db`, accession `KEGG C16641` (D-OQ1: a curated database record, with source
   and accession; not a guess). Cost of (b): one more cached ChEBI fetch, one more path to test, and the id is the KEGG
   record's, not PathBank's. **Default (a)**, recommended (b) once (a) is merged and the kit shows the coverage loss.
3. **The 15 flagged pairs (DHAA 17242, MK 6619, UMP 17277 and others): flag only, or also refuse?** Dropping them states that
   the row is the wrong compound, which is OQ-14/OQ-15's decision, so the default is flag only. The task statement called
   DHAA 17242 correct; it is the id of dehydroascorbic acid, and in the artemisinin paper DHAA is dihydroartemisinic acid, so
   it is correct for the wrong compound. Please confirm which reading you mean. Either way nothing is dropped here; if it is
   the second, the wrong-compound rows go to the identity lane (the flag list is the input).
4. **Evidence file.** Committing `chebi_cache.json` (about 105 KB: 133 ChEBI answers) is what makes the study replay
   network-free. Confirm it may live under `docs/output_quality/evidence/OQ-18/` (ChEBI is CC BY 4.0; the licence line goes in
   its sibling README). Default: yes.

## Mechanics (binding, from RULES section 3)

- Commit code and tests first (one commit, explicit pathspec, message file, `git commit -F`). Then run tests on the
  committed clean tree only, through the queue (`C:/t/vis-runs/queue.sh`), with the command in a script file.
- Never `python -`, `python -c`, a heredoc into python, or `sed -i`. Scripts are files under your scratch dir.
- After starting a queued job, wait in the foreground with the Monitor tool until `BW_EXIT=` appears in its log.
- Golden-seam test files are never edited. No LLM call, no live DB in tests or replays. The only network in this task
  is read-only GETs of ChEBI ids (no project details sent), and only in the one live study replay, never in a test.
- Docs (RESULT, evidence) in a separate commit. `git status --porcelain` clean of your files afterwards.

## Done when

- The code commit and the docs commit are on `oq/OQ-18-chebi-crosscheck`, the tree is clean, Open questions 1-4 are
  answered or carried in the RESULT doc with their options and costs.
- `tests/test_oq_18_chebi_crosscheck.py` passes; each named existing test file passes or fails exactly as on the base,
  apart from the listed edits; the suite shows no new failure.
- `docs/output_quality/results/OQ-18.md` holds: the cause as you reproduced it (including your own SELECT of rows 9230,
  40474, 1099); every compound `chebi_id` that changed on the four study runs and the nine showcase payloads with its
  reason and the proof it was wrong; the 15 flagged pairs; before and after counts of `CHEBI:` links in the SBML and of
  `chebi_id` rows in the payload; the existing-test edits with old and new assertions; what you tried that failed.
  Evidence under `docs/output_quality/evidence/OQ-18/`.
