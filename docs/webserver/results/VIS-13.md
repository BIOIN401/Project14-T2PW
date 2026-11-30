# VIS-13: stop writing wrong database ids for compounds

PO ruling (2026-11-30): "we need to fix the wrong mapping ID for sure". Branch `vis/mapping-ids`, worktree `C:/t/vis13`,
cut from webserver/refactor `694d4746`. Code `dbf183fa` + `1603aa21` (net: `pwml/writer.py`, new
`mapping/refresh_short_names.py`, new `data/pathbank_short_names.json`, new test). Working files `C:/t/vis13-work/`.
Evidence `docs/webserver/evidence/VIS-13/`.

**Summary** (round 0; review round 1 in section 9). Audit of every compound id we write (corpus + showcases): PathBank ids 548 right / 13 doubtful / 30 wrong;
plus 70 PubChem CIDs that are really KEGG Substance ids. Fixed: the 10 short-name-only PathBank matches (`MK`,
`Mg2`, `UMP`, `SAM`, `Pi`, `α-KG`, `CDG`) and the wrong row's ids that came with them: 30 ids removed, 0 added,
0 changed, 0 right ids lost. Not fixed, with options for the PO: fuzzy / ambiguous matches (17 wrong, cannot be
split from 43 right ones with the data the writer has), KEGG SIDs (patch ready, needs 3 live-run fixtures re-recorded).
The enterobactin pictures are not caused by any id we write: our dev PathWhiz draws production compound N for every
compound without a pwc-id.

## 1. What PathWhiz draws, and why the enterobactin pictures are wrong (no written id causes them)

PathWhiz draws a compound's picture only from its `pwc_id` (VIS-9 section 1.1). In our dev stack, a compound our PWML
writes **without** a `<pwc-id>` gets `PW_C` + its dev row id; on a clean dev DB that is `PW_C000004`, `PW_C000009`,
..., and MolDB draws *production* compound 4, 9, ... for it.

The three wrong enterobactin pictures the PO saw (VIS-12 `pathwhiz/enterobactin_after.png`), read from PathWhiz's own
export of that import (`C:/t/vis-pw8-work/pw/pa12/exports/f0005_8fd63a60.pwml`):

| our compound | what our PWML writes | PathWhiz's pwc_id | drawn (VIS-12 screenshot) |
|---|---|---|---|
| 2,3-dihydro-2,3-dihydroxybenzoate | local id 20000, no external id, no pwc-id | PW_C000004 (dev row 4) | production compound 4: a small branched alcohol |
| 2,3-dihydroxybenzoyl-AMP | local id 20001, no external id, no pwc-id | PW_C000009 (dev row 9) | production compound 9: a steroid |
| ferric-enterobactin complex | PathBank 41655 "Ferric enterobactin" (right), no pwc-id (VIS-9 skips 41655: PathBank's structure is broken) | PW_C000012 (dev row 12) | production compound 12: a small branched acid |

So none of the three is caused by an id we write; the same happens to every compound without a pwc-id (VIS-9: 72 of
139 showcase compounds). Production PathWhiz numbers new compounds after its last row, so there they would get an
unused pwc_id ("No Structure Available"), not a wrong picture. Section 5 shows this with the dev DB's compound ids
started at 900000. The wrong ids this task removes are wrong *claims* in the PWML (and, for an HMDB id, a wrong match
in production PathWhiz's `find_by(hmdb_id)`), not these pictures.


## 2. Audit (base `694d4746`; 97-PWML corpus + 8 showcases + ent-item6)

Every database id written for a compound (PWML `<compounds>`), against the record that id names. Scripts
`evidence/VIS-13/scripts/collect.py` (PWML + IR context), `dbrows.py` (read-only SELECT through the repo's
`PathBankDbResolver`, connection settings from the main checkout's `.env`, never read or printed),
`classify.py` (name agreement, VIS-9 rule), `sid.py` (KEGG PubChem links in the runs' enrichment blocks), `audit.py`
(table). Eye verdicts: `scripts/verdicts.json`, `scripts/ext_verdicts.json`. Table: `audit/audit_base.tsv` (every id
that is not a plain name match), `audit/audit_base.json` (all).

Rules: a PathBank id is **right** when our written name agrees with the row's own name; every other PathBank id was
judged by eye (`verdicts.json`, 87 keys: right / doubtful = a representative or related form or an ambiguous
abbreviation / wrong = a different compound). An external id is **wrong** when it is a KEGG PubChem link written as a
CID (below) or the id of a wrong PathBank row on the same record; **right** when a PathBank row carrying that id names
our compound; **unchecked** when no record on disk names it.

| id written | records | right | doubtful | wrong | unchecked |
|---|---:|---:|---:|---:|---:|
| PathBank compound id (`<id>`) | 591 | 548 | 13 | **30** | 0 |
| HMDB | 388 | 376 | 5 | 7 | 0 |
| KEGG | 526 | 482 | 1 | 4 | 39 |
| ChEBI | 553 | 458 | 3 | 5 | 87 |
| PubChem CID | 445 | 362 | 6 | **76** | 1 |
| CAS | 453 | 386 | 1 | 8 | 58 |

91 of the 641 compound records that carry any id have at least one wrong id. Showcases alone (9 files):
PathBank 83 / 5 / 4 wrong; PubChem 48 / 4 / **18** wrong.

**Four causes**, by where the wrong id was accepted:

1. **Short-name-only PathBank matches (10 records, 7 compounds).** Our name equals the PathBank row's *short name*
   and nothing else: `MK` -> 15980 Melleolide K, `Mg2` -> 58034 MG2(16:0/0:0/0:0), `UMP` -> 41234 UDP-MurNAc-pentapeptide,
   `SAM` -> 14804 (S)-2-methylbutanoic acid, `Pi` -> 629 pentacarboxylporphyrin I, `α-KG` -> 6344 ketoprofen glucuronide
   ("KG"), `CDG` -> 15706 cinncassiol D1 glucoside. These rows' short names are labels PathBank generated, not one of
   the compound's names. The other ids written for them (HMDB, ChEBI, PubChem, CAS, ChemSpider, BioCyc) are that
   wrong row's, so they are wrong too (20 more ids). Where accepted: mapping's exact-name query matches `short_name`
   (`map_ids._map_compound_exact_name`, `LOWER(short_name)=LOWER(name)`), and the name gate counts the short name as a
   name (`_candidate_display_names`); for `Pi`, `SAM`, `UMP`, `α-KG` the id reached mapping on the row already (rule
   `pathbank_compound_id`) and was confirmed by existence.
2. **Fuzzy / ambiguous PathBank matches that became the id anyway (17 wrong, 7 doubtful records besides MK and CDG).** `noreugenin` ->
   21430 Isobiflorin (fuzzy 0.35), `OSB` -> phosphoribosyl formamidocarboxamide, `L-OPS` -> Ampelopsin D,
   `menaquinone (MK)` -> menadione, `calycosin` -> its 7-galactoside, `diosgenin` -> a glycoside, `compound 2/3/5` ->
   endrin / enflurane / melizame, `tubercidin`, `moringin`, `anhydrovinblastine`, `MPT`. The mapping itself ended
   *ambiguous* and stamped no id; the id comes from `pwml/ir.py::_first_nonempty`, which falls back to
   `mapping_meta.candidates[0]` (the top fuzzy candidate) when a row has no id, and is then materialised into the
   payload by the pre-freeze projection (`prefreeze_resolution._project_db_identity`). Of the 105 records whose
   PathBank id the mapping did not stamp, 20 are wrong (3 are MK / CDG, cause 1), 7 doubtful and **78 right**, 43 of
   which nothing in the record confirms (`audit/fuzzy_open_question.txt`; section 7, question 1).
3. **KEGG PubChem links written as PubChem CIDs (70 records, 36 compounds).** KEGG's DBLINKS `PubChem:` value is a
   PubChem **Substance** id (SID). `enrich_entities._parse_kegg_entry_text` stored it as `pubchem_id` and it was
   promoted to the compound's `pubchem_cid`: heme written as CID 3334 (PathBank: fenbendazole), lactate as CID 4615
   (oxatomide), menaquinone 4086 (orciprenaline), `MK` 13418, isochorismate 4141, ... 70 of the 445 written CIDs.
   (VIS-9's "MK 13418 vs 9867602, lactate 4615 vs 107689" are this.) PathBank's own table carries some of the same
   SIDs (isochorismate, SEPHCHC, phytyl pyrophosphate), so agreement with PathBank is no proof there.
4. **Wrong upstream identifier, resolved faithfully (3 records).** `hordatine C` -> hordatine A and `L-phenyllactic
   acid` -> danshensu arrive with the other compound's KEGG id, and the PathBank row is found by it; `DHB` (an
   enterobactin paper's 2,3-dihydroxybenzoate) -> treosulfan, for which PathBank lists "DHB" as a synonym. And `MK`'s
   KEGG / ChEBI / CAS are MK 571 (verlukast): gap resolution's KEGG name search for "MK".

Not caused by an id (section 1): the enterobactin pictures.

## 3. Change

Code commits `dbf183fa` and `1603aa21` (net, against `694d4746`): `src/t2pw/pwml/writer.py` (compound records
only), new `src/t2pw/mapping/refresh_short_names.py`, new `data/pathbank_short_names.json`, new
`tests/test_pwml_vis13_mapping_ids.py` (20 tests).

**A. Short-name-only PathBank ids are not written (writer, where the written id is decided).** *(Superseded in part by the review round 1 fix, section 9: the third condition below refused correct rows.)* Where the written id is
decided (`DeterministicPwmlBuilder`, compound records), `_short_name_only_pathbank_match` refuses the PathBank id P a
record carries when all three hold:
- our name equals P's short name as the record holds it (mapping / db-match candidate or db row with id P), ignoring
  case and punctuation and a leading locant / stereo / Greek descriptor on our side (`α-KG` vs `KG`);
- neither our name ("long name (ABBR)" read as both parts) nor one of our synonyms agrees with a **full** name the
  record holds for P (VIS-9's `_same_compound_name`);
- PathBank does **not** list that short name among P's own names / synonyms. PathBank generated a short name for
  104,810 compounds; for 35,450 it is no name of the compound (`MK` for Melleolide K, `SAM`, `PI`, `UMP`, `MG2`, `KG`,
  `CDG`); for the rest it is a real abbreviation (`GTP`, `PRPP`, `UDP`, `O2`, `Neu5Ac`, `ManNAc`, `LPS`), which keeps
  its id. The 35,450 ids are data, `data/pathbank_short_names.json` (207 KB), built by the maintainer command
  `python -m t2pw.mapping.refresh_short_names` (one read-only SELECT; refuses to write on a query error, no rows, or a
  list shrinking below 90 %). Missing / unreadable / empty file: every short-name-only match is refused, one warning
  (fail closed).

A refused record is written like an unmapped compound: a local id (taken **after** every other compound's local id,
so no other compound's id moves), no `pwc-id`, no `short-name`, and every external id equal to one of the refused
row's ids is dropped (they name the wrong compound). An id from an independent source stays.

Why only this class: it is the one the record's own data plus one PathBank list can decide with no correct id lost
(sections 2 and 4). The first version (without the synonym list) also refused `GTP`, `UDP`, `O2`, `PRPP`,
`ManNAc`, `Neu5Ac`, `LPS`, `(p)ppGpp` (14 records, all right or doubtful): that is why the list exists.

**B. KEGG's PubChem link (cause 3): written, then backed out.** `dbf183fa` also stored KEGG's DBLINKS PubChem value
as `pubchem_sid` in `enrich_entities` (and renamed it on cached KEGG records), so no SID is promoted to
`pubchem_cid`. The gates then failed 3 equivalence tests (`test_equivalence_second_fixture`,
`test_equivalence_app_vs_service`, `test_equivalence_default_path`, one test each): they replay *recorded live
runs* whose enrichment blocks carry the old `pubchem_id` key. Making them pass means re-recording live-run
fixtures, which I did not do on my own: `1603aa21` restores `enrich_entities.py`; the patch and its two tests are
kept as `evidence/VIS-13/kegg_sid_patch_backed_out.diff` (section 7, question 2). It never affected the A/B: the
replays do not run enrichment (the head replays at `1603aa21` are byte-identical to those at `dbf183fa`, section 6).

Not changed: `pwml/ir.py`'s candidate fallback and the fuzzy class (section 7, question 1), the mapping's
short-name SQL match (changing mapping would change live runs in ways the stored corpus cannot measure), pipeline/,
rag/, curation/, llm/prompts/, layout. The guard covers the routes that reach the writer with a legacy / mapped id;
it cannot fire on the rename route (`pwml/db_resolver.py:463`, `apply_compound_db_resolution`), where an admitted DB
match renames the record to the row's own name, so our name and the row agree by construction; that route relies on
the D-028 admission rules instead.

## 4. No-regression proof: A/B over the corpus and the showcases

Replays from the stored payloads, no network, no LLM (`scripts/ab13.sh`): base = `git archive 694d4746` (code identical
to VIS-12's `c12r`; all 97 corpus base files and the 4 showcases checked are byte-identical to VIS-12's replays),
head = `dbf183fa` (re-checked byte for byte at `1603aa21`, section 6). One queued hold (`chain13`). Diff: `scripts/abdiff.py` -> `ab/ab13.json`, text diffs
`ab/diffs/`.

| | files | identical | differ | ids added | ids removed | ids changed | lines not explained |
|---|---:|---:|---:|---:|---:|---:|---:|
| 97 corpus + 9 showcases | 106 | 97 | 9 | **0** | **30** | **0** | **0** |

The 30 removed ids are exactly the offline expectation (`ab/expected_removals.json`, `scripts/expect.py`), on 10
compound records (7 compounds): the PathBank id of `MK` (x2), `Mg2` (x2), `UMP`, `SAM` (x2), `Pi`, `α-KG`, `CDG`, and
the ids of those same wrong rows: SAM's HMDB / ChEBI / PubChem / CAS / ChemSpider (x2), α-KG's HMDB / PubChem / CAS /
BioCyc / ChemSpider, Pi's HMDB / CAS / ChemSpider, UMP's ChEBI / PubChem. **25 are audit-wrong; the other 5 (BioCyc,
ChemSpider) are not in the audited id types but are the same wrong rows' ids. Zero right or doubtful ids removed.**

Content check (`abdiff.py`): element counts (every tag: compounds, reactions, proteins, locations, ...) equal in all
106 files; every other differing line is inside a refused compound's `<compound>` record or a reference to its
`<id>` (old -> new local id: reaction elements, compound locations); 0 unexplained lines. No other compound's id
moved. VIS-11's checker (`content_check11.py`, which compares ids) reports exactly these 9 files (6 corpus, 3
showcase) as different and 0 added records (`ab/cc13_*.json`).

Audit after the change (`ab/audit_base_vs_head.txt`):

| id | right base -> head | doubtful | wrong base -> head |
|---|---|---|---|
| PathBank | 548 -> 548 | 13 -> 13 | 30 -> **20** |
| HMDB | 376 -> 376 | 5 -> 5 | 7 -> **3** |
| KEGG | 482 -> 482 | 1 -> 1 | 4 -> 4 |
| ChEBI | 458 -> 458 | 3 -> 3 | 5 -> **2** |
| PubChem | 362 -> 362 | 6 -> 6 | 76 -> **72** (70 KEGG SIDs, not fixed: section 7 Q2) |
| CAS | 386 -> 386 | 1 -> 1 | 8 -> **4** |

Records with a wrong id: 91 -> 82. The remaining wrong PathBank ids are cause 2 (17, fuzzy) and cause 4 (3).

## 5. PathWhiz A/B (queued, project `t2pw-pwdraw`, our patched importer `C:/t/pwpr/latest`, clean dev DB per file)

`scripts/pw13.sh`, inside the `chain13` hold; stack down afterwards (`STACK_DOWN rc=0`). Four showcases with known
wrong ids: enterobactin, menaquinone (`MK`), chlorophyll (`Mg2`), lipid A (`UMP`). Three arms: **base** PWMLs,
**head** PWMLs (standard harness), **off** = head PWMLs through a copy of the harness whose rake runs
`ALTER TABLE compounds AUTO_INCREMENT = 900000` after each reset (`scripts/harness_off_rake.diff`; an experiment,
not committed anywhere; the standard rake was copied back into the work copy afterwards, `RAKE_RESTORED rc=0`).
Per compound, the pwc_id PathWhiz gave it, read from PathWhiz's own export (`scripts/pwpics.py`,
`pathwhiz/pwpics_all.json`):

| file | imported, errors (base / head / off) | our pwc-id kept | dev-DB pwc_id (base, head) | unused pwc_id >= PW_C900000 (off) |
|---|---|---:|---:|---:|
| enterobactin | yes, 0 / 0 / 0 | 9 | 3 | 3 |
| menaquinone | yes, 0 / 0 / 0 | 5 | 6 | 6 |
| chlorophyll | yes, 15 / 15 / 15 | 10 | 15 | 14 (+1 got PW_C000001) |
| lipid A | yes, 22 / 22 / 22 | 4 | 28 | 27 (+1 got PW_C000001) |

- Base vs head: 4/4 imported in both, error messages and created-record counts identical (`pwcmp_base_head.txt`).
  The refused compounds now carry a local `<id>` instead of the wrong PathBank id; PathWhiz gives them the same
  dev-DB pwc_id as before (`MK` PW_C000010, `Mg2` PW_C000023, `UMP` PW_C000011), because they never had a pwc-id
  (VIS-9's name check already refused them). **So the picture in our dev stack is unchanged by this fix**; what
  changes is the PWML's claim (MK is no longer "Melleolide K") and, for records whose wrong row brought an HMDB id
  (`SAM`, `Pi`, `α-KG`, corpus only), the HMDB that production PathWhiz's `find_by(hmdb_id)` would have matched to
  the wrong compound and its picture.
- The enterobactin three: PW_C000004 / 000009 / 000012 in base and head (production compounds 4, 9, 12); in the
  **off** arm PW_C900003 / 900008 / 900011, numbers no PathBank compound has, i.e. no structure instead of a wrong
  one. Same for every other compound without a pwc-id (off column), errors and created counts identical to head
  (`pwcmp_head_off.txt`). One compound per file (chlorophyll's first, `Glu-tRNAGlu`; lipid A's `UDP-GlcNAc`) still
  got PW_C000001 in the off arm (a quirk of the first insert; not chased).
- **No pictures in any arm today: MolDB is down** (`moldb.wishartlab.com/molecules/PW_C007748/image.png` -> HTTP
  502 at 13:15, unreachable later). Every structure box is a broken image or blank, including compounds with their
  correct pwc-id (chorismate PW_C007748), so the screenshots (`pathwhiz/*_zoom.png`) cannot show structures; the
  pwc_id table above is the evidence. The broken bacterium / chromosome images are also there (separate asset
  issue, not touched).

## 6. Tests and gates

New `tests/test_pwml_vis13_mapping_ids.py`, 20 tests through the real writer: the 7 refused matches (`MK`, `Mg2`,
`UMP`, `SAM`, `Pi`, `α-KG`, `CDG`) get a local id, no pwc-id / short-name and none of the wrong row's ids; 7 kept
(`GTP`, `PRPP`, `Neu5Ac`, `O2`, `UDP-Glc`, `Kdo`, `lactate`); a synonym agreeing with the full name confirms; an
independent id of a refused record stays; other compounds keep their local ids; missing / empty / unreadable list
refuses every short-name-only match with one warning. (`noreugenin` and the enterobactin compounds are not pinned:
the first is open question 1, the second are not an id problem, section 1.) No existing test edited, no fixture
re-recorded, no output bytes of a pinned fixture changed.

| run | HEAD | result |
|---|---|---|
| `dev1` (new + VIS-9 tests, enrichment tests) | dirty tree before the code commit | 54 + 53 passed, 1 failed (my test's expectation, fixed before commit); BW_EXIT=0, 0 survivors |
| `chain13` (A/B, PathWhiz, focused, suite2) | `dbf183fa`, clean | A/B and PathWhiz as sections 4-5; focused pwml 365, render 54, fpw 22, corpus 56, enrich 123 passed; **equivalence second fixture 1 failed**; SMOKE 511; golden 2 / 8 / 4 / 24; equivalence run / **app-vs-service 1 failed** / **default path 1 failed**; vision 370 + 1 skip; web 85; BW_EXIT=0, 0 survivors -> the SID change was backed out (section 3 B) |
| `chain13b` (head replays, focused, suite2) | `1603aa21`, clean (`git status` empty) | head replays byte-identical to `dbf183fa`'s (106 / 106, `ab/head_vs_head2.txt`); focused pwml **363**, render **54**, final-payload writer **22**, corpus tests (orch768 / 772 / 772b / 774s) **56**, enrichment + map_ids **123**, equivalence second fixture + canonical **37** passed; SMOKE **511**; golden seams **2 / 8 / 4 / 24** (unedited); equivalence **8 / 14 / 6**; vision **370 + 1 skipped**; web **85**. **BW_EXIT=0, FINAL SURVIVING COUNT 0** |

Logs: `logs/dev1.log`, `logs/chain13.log`, `logs/chain13b.log`.

## 7. Open questions (product owner)

1. **Fuzzy / ambiguous PathBank matches (17 wrong, 7 doubtful ids still written; `noreugenin` -> Isobiflorin is one).**
   They come from `pwml/ir.py::_first_nonempty`, which takes `mapping_meta.candidates[0]` as the id when the mapping
   ended ambiguous, then the pre-freeze projection writes it into the payload. The same fallback gives 78 right ids
   (2,3-dihydro-2,3-dihydroxybenzoate, α-ketopantoate -> 2-dehydropantoate, H2NTP, strictosidine,
   phosphoribosylamine, Chlide b, Pchlide, ...); for 43 of them nothing in the record confirms the match (the name
   matches only a PathBank *synonym* we do not hold at export, or no name at all). Numbers:
   `evidence/VIS-13/audit/fuzzy_open_question.txt`. Options:
   (a) **refuse every unconfirmed one** (the brief's rule): removes 17 wrong + 7 doubtful, loses 24 right ids on the
       stored corpus, 43 counting the 19 whose mapping ended "novel". Breaks the no-loss rule; not done.
   (b) **confirm with PathBank synonyms at mapping time**: the fuzzy query (`PathBankDbResolver.map_compound`) already
       SELECTs `synonyms`; keep them on the candidate and let the writer accept an unstamped id only when our name
       (or its "(ABBR)" part) is the row's name or one of its synonyms. Measured on the audit
       (`audit/option_b_synonyms.txt`): refuses 19 wrong + 4 doubtful, keeps 73 right, **loses 5 right**
       (α-ketopantoate x2, H2NTP, strictosidine, phosphoribosylamine) and keeps 1 wrong (`menaquinone (MK)` ->
       menadione: PathBank lists "Menaquinone" as a menadione synonym). Does nothing for stored payloads (old
       candidates hold no synonyms). Cost: ~20 lines in `map_ids` + a writer rule; needs a live-run A/B.
   (c) **remove the candidates[0] fallback in `pwml/ir.py` and the pre-freeze copy** (outside this task's boundary):
       ambiguous rows get no id in new runs. Loses the 78 right ones too. Not recommended without (b).
   (d) leave as is (current). Recommendation: (b) as its own task, if the PO accepts losing those 5 right ids for 19 wrong ones (the no-regression rule needs that ruling).
2. **KEGG PubChem SIDs written as PubChem CIDs (70 of 445 written CIDs, 36 compounds; heme -> fenbendazole's CID,
   lactate -> oxatomide's).** The fix is ready (`evidence/VIS-13/kegg_sid_patch_backed_out.diff`: ~15 lines in
   `mapping/enrich_entities.py` + 2 tests) but changes the enrichment block of every payload whose KEGG record has a
   PubChem link, including the three recorded live runs the equivalence tests replay (`pubchem_id` -> `pubchem_sid`
   under `enrichment/compound/kegg/cross_references`, and no `pubchem_cid` promoted from it). Options:
   (a) **apply it and re-record those three fixtures** in a fixture-only commit (the recorded live payloads then hold
       the renamed key; the tests stay strict). Cost: about an hour incl. gates; the fixtures stop being byte-for-byte
       live recordings for that key.
   (b) a narrower version that leaves the KEGG block untouched and only stops the promotion to `pubchem_cid` (and the
       top-level cross reference): the same 3 tests still change (the merged `cross_references` and `pubchem_cid`
       leaves), so it needs (a)'s re-record too.
   (c) leave: wrong CIDs keep being written for new runs. Stored payloads keep theirs in any case (the IR does not
       record where `pubchem_cid` came from; a corpus re-enrichment would clear them after (a)).
   Recommendation: (a).
3. **Our local PathWhiz draws production compound N for a compound with no pwc-id** (section 1). This is the
   cause of the enterobactin pictures, and of most wrong pictures in our dev stack (VIS-9: 72 of 139 showcase
   compounds). Options: (a) in the PathWhiz harness, start the dev DB's compound ids above PathBank's range after each
   reset (one line, `ALTER TABLE compounds AUTO_INCREMENT = 900000`; tried in section 5 as an experiment, not
   committed): those compounds then show no picture instead of a wrong one; harness file is outside this repo's
   track; (b) leave: production numbers new compounds after its last row, so this never happens there.
   Recommendation: (a), so the PO's screenshots show what production would.
4. **SBML exports still carry a refused row's ids.** The writer drops them from the PWML only. The SBML
   exporters (`src/t2pw/clean_model/export/sbml.py`, `src/t2pw/sbml/json_to_sbml.py`) read the payload / IR and still
   annotate a refused record with the wrong row's ids: the lipid A showcase's `UMP` keeps `CHEBI:17277` and PubChem
   `440448` in `ours.sbml` at base and head (4 occurrences each). Options: (a) apply the same decision in both exporters
   (export the predicate from the writer, ~10 lines each, PWML-output track); (b) apply it once, upstream, so every
   exporter sees the cleaned record (needs `pwml/ir.py` or mapping; outside this boundary); (c) leave. Recommendation:
   (a) in the PWML-output track.
5. **`MK`'s other ids are MK 571 (verlukast)** (KEGG C11239, ChEBI 6619, CAS): gap resolution's KEGG name search
   (`curation/`, outside the boundary) accepted "MK 571" for "MK". The `<id>` is gone; these three stay. Same class
   as cause 4 (`hordatine C`, `L-phenyllactic acid`, `DHB` -> treosulfan). Options: a name gate on gap-resolution
   KEGG hits (curation change, needs its own ruling) or leave.

## 8. Dead ends and slips

- First writer rule (short name alone, plus record-held full name / synonyms) refused 24 records offline (mirror,
  `scripts/mirror.py`), 14 of them right or doubtful (`GTP` x5, `UDP`, `O2`, `PRPP`, `ManNAc`, `Neu5Ac`, `LPS` x2,
  `(p)ppGpp` x2): our records do not hold PathBank's synonyms. Fixed with the PathBank list of generated short names
  (section 3); never committed.
- A rule that also refuses unconfirmed fuzzy / ambiguous ids: measured, loses 24-43 right ids; deferred (Q1).
- A PathBank synonym snapshot at export (to confirm fuzzy names): the `synonyms` column is 22 MB for 276,783 rows;
  dropped.
- The enterobactin pictures: looked for a written id first; PathWhiz's own export shows dev-DB pwc_ids
  (PW_C000004/9/12), section 1.
- The audit's first PathBank-row dump was 37 MB (every row carrying a written external id); the evidence copy keeps
  (id, name) of 4 rows per id (`audit/pathbank_rows.json`, 0.2 MB).
- Slip: one exploratory `grep -l ... $f` ran with an empty `$f` and waited on stdin for 2 minutes; stopped by its
  task id (my shell, no python). The dev test run `dev1` failed 1 of 55 on my test's expectation (ChEBI ids are
  promoted with the `CHEBI:` prefix); fixed in the test before the code commit.
- DB measurements (`dbrows.py`, `shortsyn.py`, `dbsize.py`, `run_refresh.py`) ran outside the queue: single read-only
  SELECTs, seconds each, no test or replay.


## 9. Review round 1 fixes (review verdict CHANGES_REQUESTED; code commit `27df85ec`)

**F1 [blocking]: "short name not among PathBank synonyms" refused correct rows.** PathBank's synonyms column often
omits a real abbreviation: `Gln` L-glutamine 500, `Pro` 106, `Man` 111, `S1P` 188, `aKG` 134, `ACP` 104621 and
duplicate rows (`Arg` 281137, `Orn` 108676, `cAMP` 284410, `CoA` 112813 / 112818, `PRPP` 108758) were all in the
list, and the reviewer's probe (abbreviation as the record name, full name only on the candidate) refused all of
them. The corpus A/B never met them, so section 4's "0 right lost" held only for the corpus.

New rule (`writer._short_name_only_pathbank_match`): a short-name-only match is **kept** when the short name is one
of the row's own names (as before) or the row is drawn in PathBank's curated pathways (rank <= 3, 3,031 compounds);
otherwise it is **refused only on a sign that the short name means another compound**:
- the short name is a different compound's name or synonym (`owned`: `UMP` -> uridine 5'-monophosphate, `SAM` ->
  S-adenosylmethionine, `PI` -> phosphate, `MG2` -> Mg2+). "Different" needs evidence: an HMDB / KEGG / ChEBI id or
  InChIKey both rows carry that differs, or only one of them carrying any, and no name / synonym in common (so the
  id-less duplicates "Arginine", "ORNITHINE", "CoenzymeA" are not different). A short name with a charge sign is
  compared with it (`H+` is not histidine's `H`), one without, without (`Mg2` = `Mg2+`);
- our name matches only after dropping a Greek letter (`α-KG` -> "KG", ketoprofen glucuronide);
- the short name is shared by different rows (`shared`) **and** the record holds that tie (`MK`: Melleolide K,
  Momordicoside K, Melongoside K, Moracin K as candidates; `CDG`).
`data/pathbank_short_names.json` (441 KB) now holds `not_synonym` 35,450, `owned` 13,807, `shared` 22,784,
`curated` 3,031, built by `refresh_short_names.build()` from two read-only SELECTs (compounds; compound locations of
rank <= 3 pathways); the offline rebuild from the saved SELECTs gives the same counts. A missing or malformed file
(any of the reviewer's shapes) still refuses every unconfirmed short-name-only match, one warning.

**Mechanisms measured** (`scripts/evalmech.py` -> `review1/evalmech3.json`, `evalmech3_summary.txt`; the chosen one
re-run through the real writer: `scripts/writerprobe.py` -> `review1/writerprobe.json`). Sets: the 10 audit-wrong
corpus / showcase records in their real record shape; the reviewer's 12 correct rows; a systematic probe of 141
abbreviations (20 amino-acid codes, sugars Glc Gal Fru Man Rib Xyl Ara Fuc Rha GlcNAc GalNAc ManNAc Neu5Ac GlcA GalA
Kdo Hep, nucleotides / cofactors AMP..UTP, dNTPs, NAD(H), NADP(H), FAD, FADH2, FMN, CoA, AcCoA, SAM, SAH, THF, PLP,
TPP, ThDP, ions, lipids, the reviewer's list) against every PathBank row with that short name (1,854 row cases in the
list); and every curated compound whose short name is not its synonym (2,459 cases, its own short name as our name).
Two record shapes: "single" (the reviewer's: only that row as candidate) and "tie" (all rows sharing the short name
as candidates, as an ambiguous exact-name match leaves them).

| mechanism | audit-wrong refused | reviewer's correct lost (single / tie) | probe right lost (single / tie) | probe wrong refused (single) | curated lost (single / tie) |
|---|---:|---:|---:|---:|---:|
| round 0: every `not_synonym` row | 10 / 10 | 12 / 12 | 24 / 24 | 1,828 | 2,459 / 2,459 |
| (b) curated exemption only | 10 / 10 | 7 / 7 | 8 / 8 | 1,828 | 0 / 0 |
| (c) owned or shared (no curated exemption) | 10 / 10 | 2 / 2 | 9 / 9 | 1,825 | 260 / 260 |
| (c) + record tie, no exemption | 10 / 10 | 2 / 8 | 9 / 17 | 1,825 | 260 / 295 |
| (b)+(c): owned or shared, curated exempt | 10 / 10 | 1 / 1 (ACP) | 1 / 1 | 1,825 | 0 / 0 |
| **chosen: (b)+(c) owned, Greek, shared only with a record tie, curated exempt** | **10 / 10** | **0 / 1 (ACP)** | **0 / 1** | **1,560** | **0 / 0** |

(a) a hand keep-list was not chosen: it fixes only the names someone thought of. `SAM` (S-adenosylmethionine) is in
the probe but PathBank's only `SAM` row is (S)-2-methylbutanoic acid, so refusing it is right (it is also `owned`:
"SAM" is S-adenosylmethionine's synonym). UMP's wrong row 41234 is not drawn in a curated pathway, so the curated
exemption keeps nothing wrong from the audit. In the probe, curated rows count as "right" whatever their short name
(e.g. `Glu` -> beta-D-glucose is curated); the exemption keeps those as before, it never adds an id.

**Trade-off left (tie shape only): `ACP`.** `ACP` is the generated short name of two different rows (acyl-carrier
protein 104621, adenosyl cobinamide phosphate 7738), neither curated, exactly like `MK`. When the record holds both
as tied candidates, the rule refuses it, as it must for `MK`; with one candidate (the reviewer's shape) it is kept.
No data the writer holds separates the two cases; base wrote whichever candidate came first. No corpus or showcase
record has this tie.

**F2:** `test_refresh_short_names_builds_fails_closed_and_guards_shrinking` (fake DB: `build`, refusal on a query
error without repeating its message, on no rows, the shrink guard and `--allow-shrink`).
**F3:** section 3 now says the guard cannot fire on the rename route (`pwml/db_resolver.py:463`), which relies on the
D-028 admission rules; "covers every route" removed.
**F4:** open question 4 (SBML exporters still carry a refused row's ids, e.g. UMP `CHEBI:17277` / CID `440448`).

Tests (`tests/test_pwml_vis13_mapping_ids.py`, now 40): `KEPT` gains Gln, L-Gln, Pro, Man, S1P, aKG, ACP and the
duplicates Arg, Orn, cAMP, CoA, PRPP; `REFUSED` cases carry their corpus shape (MK and CDG with their tie); MK
without a tie is kept (pinned); the malformed-list shapes of the reviewer's probe fail closed.

**A/B re-run** (`chain13c`, head `27df85ec`): the 106 head replays are byte-identical to round 0's head
(`review1/head_vs_head3.txt`), so the A/B is unchanged (`review1/ab13_r1.json`: 97 identical, 9 differ, 30 ids
removed, 0 added, 0 changed, 0 unexplained lines; the same 30 as `review1/expected_removals_r1.json`) and the
PathWhiz A/B of section 5 stands (same PWML bytes; not re-run).

Gates at `27df85ec` (`chain13c`, queue, `logs/chain13c.log`; the tree had only this record's uncommitted docs edits):
focused pwml **383** (VIS-13 tests 40), render **54**, final-payload writer **22**, corpus tests **56**, enrichment +
map_ids **123**, equivalence second fixture + canonical **37** passed; SMOKE **511**; golden seams **2 / 8 / 4 / 24**
(unedited); equivalence **8 / 14 / 6**; vision **370 + 1 skipped**; web **85**; **BW_EXIT=0, FINAL SURVIVING COUNT 0**.
No fixture re-recorded, no existing test edited. suite2 re-run on the clean tree after the docs commit: below.

Slip (round 1): while reading a file I typed one `python -I -` with stdin from `/dev/null` (the FIRST RULE pattern);
it waited and was stopped by its task id within two minutes; no python process left (checked by command line).

suite2 on the clean tree at docs head `0049e028` (code `27df85ec`; `logs/suite13d.log`, `git status` empty): SMOKE **511**;
golden seams **2 / 8 / 4 / 24**; equivalence **8 / 14 / 6**; vision **370 + 1 skipped**; web **85**; **BW_EXIT=0, FINAL SURVIVING COUNT 0**.

## 10. Review verdicts and merge (orchestrator, 2026-11-30)

- Independent ws-reviewer (opus), two rounds. Round 1 on `f2120ca3`: **CHANGES_REQUESTED**. F1, blocking: "short name not among PathBank synonyms" also refused correct abbreviations (Gln 500, Pro 106, Man 111, S1P 188, aKG 134, ACP 104621, plus duplicate rows of Arg, Orn, cAMP, CoA, PRPP), shown by a queued probe. F2 to F4 were notes. Fixed in `27df85ec` (section 9).
- Round 2 on `ed492642`: **APPROVE WITH NOTES**. The probe was re-run (`rev13-probe2`, BW_EXIT 0, 0 survivors): all round-1 rows are kept, and an old-format list fails closed. The A/B is byte-identical to round 0: 30 removed, 0 added, 0 changed, 0 right ids lost.
- Merged as `d95b7d15` = webserver/refactor `694d4746` + `vis/mapping-ids` `ed492642`, with no conflicts, in the detached worktree `C:/t/merge-vis13`. `git diff 0049e028 d95b7d15 -- . ':!docs'` is empty, so the merge tree's code equals the tree suite2 passed on (`logs/suite13d.log`: SMOKE 511, golden seams 2/8/4/24, equivalence 8/14/6, vision 370 + 1 skipped, web 85, BW_EXIT 0, 0 survivors). No separate post-merge run, as with the R5, VIS-10 and VIS-12 precedent.
- Orchestrator decision (N2): ACP in the tie shape is refused. Two different non-curated rows share the generated short name "ACP", and the base's pick depended on candidate order. That is a genuinely ambiguous id, not a correct-id loss. The PO confirms or overrides this as open question 8 below.

### Open questions added at merge (reviewer round 2 notes)

7. **(N1) Curated rows still matched on a wrong short name.** Curated rows are exempt before the owned and tie checks run, so these wrong ids are still written, as they were by the base (no regression):
   - `G6P` -> 969 glucosamine 6-phosphate or 43030 gluconate 6-phosphate, with the 3-row G6P tie held
   - `F6P` -> 41456 fructoselysine 6-phosphate
   - `Glu` -> 395 alpha-D-glucose, with L-glutamate held as the tie
   - `MAG` -> 40622 mycophenolic acid glucuronide
   
   G6P, F6P and Glu are common in glycolysis texts. Option (a): "owned, or a held tie, overrides curated". It touches 46 rows that are owned and curated and 252 that are shared and curated, and each needs an eye check before it could ship, because S1P (curated and shared) would be lost in the tie shape. Cost: one implementer round plus an eye audit of about 300 rows. Option (b): leave as is. Recommendation: (a), as the next mapping task.
8. **(N2) ACP tie shape.** Refused, per the orchestrator decision above. Confirm, or rule that the base's order-dependent pick should be kept.
9. **(N3) "Different compound" needs a shared id type.** Two rows that share no id type (no ids at all, or HMDB only against KEGG only) count as the same compound, so the wrong row is kept. This is the same as the base. The fix needs a name or formula fallback, which would be a follow-up.
