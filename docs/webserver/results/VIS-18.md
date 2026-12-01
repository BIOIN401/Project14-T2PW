# VIS-18: an accurate fallback for ambiguous compound mappings

PO ruling 2026-11-30 (HANDOFF-2026-11-30 ruling 2): "we need to use that fall back consistently, we should have an
accurate fall back". Branch `vis/accurate-fallback` (worktree `C:/t/vis18`), cut from webserver/refactor `9c559e30`.
Code commits `80106dce`, `a6ce97de`, `20fe6d41`, `6d88b968` (text only). Review round 1: `0b01c5df` (section 9). Working files `C:/t/vis18-work/`. Evidence
`docs/webserver/evidence/VIS-18/`.

**Review round 1 (section 9) supersedes sections 1-4 where they differ:** PathBank's synonyms now come from a data list
at export time (`data/pathbank_compound_names.json.gz`), the reviewed rows are down to 2 (phosphoribosylamine,
menaquinone), the relaxed-fuzzy gate in `map_compound` is removed (follow-up), and the final stored A/B is 21 removed
(17 wrong, 4 doubtful), 0 right lost, 0 added, 0 changed; bucket 78 / 17 / 7 -> 78 / 0 / 3.

**Summary.** When a compound mapping ends ambiguous, the id still comes from the top candidate, but only when one
confirmation step (`src/t2pw/mapping/compound_confirm.py`) says the candidate is the compound we name. Every route
uses that step: the `candidates[0]` fallback in `pwml/ir.py`, the PWML writer (stored and new payloads already carry the
fallback id on the row), both SBML exporters through the VIS-17 guard, and the PathBank resolver (a relaxed fuzzy match
is mapped only when confirmed). On the stored corpus and showcases the ambiguous-fallback bucket goes from **78 right /
17 wrong / 7 doubtful** to **78 right / 0 wrong / 1 doubtful**: 23 PathBank ids removed (17 wrong, 6 doubtful), **0
right lost, 0 added, 0 changed**, every other PWML line identical. All five ids VIS-13 option (b) lost are kept. No test
or fixture was edited to pass. The live A/B was blocked on free RAM and is a follow-up (section 5).

## 1. What confirms a candidate

`confirm_candidate(record, candidate)` returns why the candidate is the record's compound, or None:

| evidence | rule |
|---|---|
| reviewed `different` row | refuses, whatever else agrees (`menaquinone` -> 1260 Menadione: PathBank lists "Menaquinone" as a menadione synonym) |
| name | our name, either part of "long name (ABBR)", or one of our synonyms equals the candidate's name or a PathBank synonym it holds, after: case, punctuation, Greek letters spelled out, one stereo descriptor only one side states, "-ic acid" = "-ate" (the writer's VIS-9 comparison, moved here verbatim); for an acid name "alpha-" = "2-" and "keto" = "oxo"; a leading lower-case "p-" = "4-"; PathBank's trailing "-P" = "-phosphate" |
| PathBank short name | our name equals the candidate's short name AND VIS-13's `pathbank_short_names.json` shows that short name is one of the row's own PathBank names (not `not_synonym`, `owned` or `wrong_short_name`): `H+` -> Hydrogen Ion, `UDP`, `CoA`, `O2`. A short name PathBank generated (`Clove 3`, `MK`) never confirms. |
| ids | a KEGG, ChEBI or HMDB id the record holds equals the candidate's id of that type |
| structure | the record's InChIKey equals the candidate's (protonation character aside) |
| reviewed `same` row | `data/compound_confirmations.json`, 9 rows, each with its reason |

Nothing confirms -> no id: the record is written like a VIS-13 short-name refusal (local id after every other
compound's, no pwc-id, no short-name, the candidate row's ids dropped). Formula alone is not evidence: isomers share a
formula (glucose / fructose).

**Which ids are fallback ids** (`fallback_candidate`): the record's PathBank id equals its mapping's top candidate, the
mapping did not stamp it (resolution not `matched`, no `pathbank_compound_id` in `mapping_meta`, mapping status not
`mapped`) and no admitted database row holds it. Ids the mapping stamped and ids of the D-028 rename route are not
touched (VIS-13 audit: 486 stamped ids and the 22 bucket records whose id a database row holds, all unchanged).

**Reviewed rows** (`data/compound_confirmations.json`): 8 `same`, each naming the PathBank synonym or fact that
confirms it: `2,3-dihydro-2,3-dihydroxybenzoate` -> 40770, `ferric-enterobactin complex` -> 41655,
`2,3-dihydroxybenzoate` -> 296, `gamma-butyrobetaine` -> 899, `α-ketopantoate` -> 40972 (PathBank synonym
"2-ketopantoate"), `H2NTP` -> 42912 ("h2ntp"), `3-ketodihydrosphingosine` -> 1139, `6,7-dimethyl-8-ribityllumazine` ->
1973; and `phosphoribosylamine` -> 882 5-Phosphoribosylamine, which no rule reaches (PathBank's synonyms all carry the
locant; dropping a locant is not safe in general: hydroxybutyrate has 2-, 3- and 4- forms). One `different` row:
`menaquinone` -> 1260. A missing or unreadable file: the rules alone decide (one warning; pinned by a test).

Why candidates do not carry PathBank's synonyms: the first version kept them on every candidate. The gate chain then
failed the four recorded-live-run equivalence files: `mapping_meta` reaches LLM prompts and the recorded DB queries
(15 LLM and 1 DB request missed). So candidates are exactly as at base; `map_compound` holds the row synonyms only
locally, for its own relaxed-fuzzy decision, and the reviewed rows cover the synonyms the corpus needs (question 3).

## 2. Change

- New `src/t2pw/mapping/compound_confirm.py` (the step above; a leaf module importing only `t2pw.paths`). The writer's
  name helpers (`_compound_name_parts`, `_same_compound_name`, `_name_variants`, `_GREEK_LETTERS`) moved here verbatim;
  the writer imports them under the old names (VIS-9's tests call `writer._same_compound_name`).
- New `data/compound_confirmations.json` (9 reviewed rows).
- `pwml/ir.py::_first_nonempty`: the `candidates[0]` fallback takes a PathBank compound candidate only when confirmed.
- `pwml/writer.py`: `_refused_pathbank_rows` = the VIS-13/16 short-name refusal, then an unconfirmed fallback id; used
  where the compound ids are decided. Payloads already hold the fallback id on the row (the pre-freeze projection put it
  there, question 1), so this is where the output changes.
- `pwml/compound_id_guards.py`: the SBML guard calls `_refused_pathbank_rows` (one decision for PWML and both SBMLs).
- `mapping/map_ids.py` (`PathBankDbResolver.map_compound`): a relaxed fuzzy top candidate (score 0.74-0.9, no exact
  name or synonym) is mapped only when confirmed (with the row's synonyms held locally); otherwise it stays an
  ambiguous candidate. No SQL changed; candidates unchanged.
- New test `tests/test_vis18_accurate_fallback.py` (new capability): noreugenin refused; the four option-(b) compounds
  kept; wrong refused / right kept in their corpus shapes (incl. H+, UDP, CoA by short name, p-coumaroyl-CoA, DHBP);
  `MK` (a generated short name) refused; stamped ids untouched; the IR fallback; the `different` row; the missing-file
  case; SBML parity (both exporters drop noreugenin's PathBank id); the resolver does not map `coenzyme A` -> `coenzyme A
  disulfide` (relaxed 0.80, which the base mapped), maps it when a PathBank synonym confirms it, still maps
  `D-glucose 6-phosphate`.

Not changed: `pwml/compound_resolution.py::_first_nonempty` (the pre-freeze projection's copy), question 1;
pipeline/, rag/, curation/, llm/prompts/.

## 3. Offline evaluation

`scripts/eval18.py`: every PathBank id the VIS-13 audit judged, its IR record at base (VIS-17 head replays =
`9c559e30` code), fallback ids marked, the step run on the record as it is (`audit/eval18_summary.txt`, rows
`audit/eval18_stored_and_newrun.json`; its "newrun" column is what candidates carrying PathBank synonyms would add,
question 3).

| 83 fallback ids (the other 22 bucket records are held by a database row) | right | wrong | doubtful |
|---|---:|---:|---:|
| base: written | 56 | 20 (3 already refused by VIS-13: MK x2, CDG) | 7 |
| head: kept | **56** (name 32, reviewed 19, ids 3, short name 2) | **0** | 1 (LPS: short name, as at base) |

The id confirmations are independent of PathBank: the record's ChEBI comes from ChEBI's own name search in the
final-payload fill, its KEGG from that ChEBI entry (checked on lipid A `laurate`: `final_payload_fill` source ChEBI,
match `exact_synonym` / `cross_reference`). The relaxed-fuzzy gate meets one stamped corpus id (`Fe3` -> Fe3+), kept by
name (`audit/relaxed_fuzzy.txt`).

**VIS-13 option (b)'s five losses, all kept:** α-ketopantoate x2 (corpus 128, coenzyme-a showcase) -> 40972
2-dehydropantoate (reviewed row); H2NTP (corpus 138) -> 42912 (reviewed row); strictosidine (corpus 119) -> 96935
(ids: KEGG C03470, ChEBI 17559 from ChEBI's name search); phosphoribosylamine (corpus 130) -> 882 (reviewed row).

## 4. No-regression proof: stored corpus and showcases (A/B)

Replays from the stored payloads, no network, no LLM, VIS-17's replay scripts unchanged (`scripts/ab18.sh`): base =
`git archive 9c559e30`, head = `git archive 20fe6d41` (`6d88b968` changes text only). Queued (`ab1`, `ab3`, BW_EXIT 0,
0 survivors). PWML diff: VIS-13's `abdiff.py` -> `ab/ab18.json`; classification against the VIS-13 audit:
`scripts/classify18.py` -> `ab/classify18.json`. SBML diff: VIS-17's `abdiff17.py` -> `ab/ab18_sbml.json`.

| PWML, 97 corpus + 9 showcases | files | identical | differ | ids removed | added | changed | unexplained lines |
|---|---:|---:|---:|---:|---:|---:|---:|
| base `9c559e30` vs head | 106 | 89 | 17 | **23** | **0** | **0** | **0** |

The 23 removed ids are PathBank `<id>`s of fallback records: **17 audit-wrong** (noreugenin x2 -> Isobiflorin, OSB x2,
menaquinone (MK) -> menadione, MPT x2, diosgenin x2, L-OPS, anhydrovinblastine, compound 2 / 3 / 5, tubercidin,
calycosin, moringin) and **6 audit-doubtful** (DMK x2, demethylmenaquinone (DMK), cardiolipin, PMEA, oxime). **0
right.** No external id, pwc-id or short-name changed (the base wrote none of the candidate rows' ids for these
records). Element counts (compounds, reactions, proteins, locations, every tag) are equal in all 106 files; every other
differing line is a reference to a refused compound's id (old -> new local id). PWML export succeeds on the same 97 of
152 corpus runs on both sides.

**Ambiguous bucket (the 105 written ids the mapping did not stamp): 78 right / 17 wrong / 7 doubtful -> 78 / 0 / 1.**

SBML (322 files: ours.sbml and json_to_sbml of all 152 corpus payloads and 9 showcases): 0 species or reaction changes,
0 annotations removed or added except json_to_sbml's `pathwhiz:species_id` of the 28 refused compounds (their PathBank
id replaced by a 29000+ local id, VIS-17's counter; 4 existing counter ids shift). 21 are the PWML's refusals; 7 sit in
runs whose PWML export fails on both sides, outside the VIS-13 audit, judged here (`ab/sbml_only_verdicts.json`):
alanine -> beta-alanine, ThDP -> tetrahydrodipicolinate, MenD's intermediate I / II -> peptidoglycan lipid I / II,
hexadecenal -> phytal (wrong, 5); cardiolipin, ceramide-1-phosphate (doubtful, 2). 0 right.

Fixtures: the ORCH-768 replay corpus (3 recorded legs) and the four recorded-live-run equivalence files pass unedited;
the ORCH-768 sour-taste leg is where the `H+` short-name rule came from (section 7).

## 5. Live-run A/B

**Blocked on RAM; not run.** The two legs (furochromone PMC11961743 with noreugenin, coenzyme A PMC11487621 with
α-ketopantoate, strict, on `git archive 20fe6d41`; `scripts/live18.sh`, `live_both.sh`) were queued at 23:59 behind a
6 GB free-RAM floor (the standing rule for one sprint Python job). Free RAM stayed below it the whole time: 5 GB at
queueing, 4 GB at 00:15, 3 GB at 00:25, 2 GB from 00:35 to 01:01 (held by the user's browser / editor, Docker / WSL and
the kernel leak since boot, none of it ours). The orchestrator capped the wait at 45 more minutes from 00:16; at 01:01
the leg had not got the lock, so I cancelled only my queued job (task stop, then my orphaned queue shell by PID); no leg
started, nothing ran. The replay half is ready (`scripts/map_replay.py`: every compound name through
`map_compound_row` on base and head, read-only, via the live launcher; `live_ab.sh` in the work dir: mapping + PWML /
SBML export of the same stage outputs on base and head).

The no-regression proof is therefore the stored-corpus A/B (section 4: 23 removed, 17 wrong + 6 doubtful, 0 right lost,
0 added / changed; SBML 0 right lost) plus the recorded-live-run fixtures, which replay recorded live runs through the
head unchanged (four equivalence files and three ORCH-768 legs, section 6). What only a live run can show, and the
follow-up must measure: the relaxed-fuzzy gate in `map_compound` (question 5) and right fallback ids that no stored run
holds (question 3).

**Follow-up (live A/B):** when at least 6 GB is free, run `live_both.sh` (queued), then `live_ab.sh` with a spec of the
two leg dirs, and diff the ids as in section 4.

## 6. Tests and gates

New test `tests/test_vis18_accurate_fallback.py`: 29 tests (new capability; it imports `compound_confirm`, absent at
base, so it cannot pass there; its PWML / SBML cases are base-wrong by construction: base writes 21430 for noreugenin).

Final gate chain `chain2` (`scripts/chain18.sh`), one queued hold, clean tree at `b797350e` (code `6d88b968`; `git
status` empty before and after), log `logs/chain2.log`, **BW_EXIT=0, FINAL SURVIVING COUNT 0**:

| set | result |
|---|---|
| VIS-18 + VIS-17 SBML + clean-model SBML + SBML render + process normalizer + db resolver / candidate tests | 167 passed |
| every `tests/test_pwml_*.py` (VIS-9/13/15/16 included) | 466 passed |
| render / final-payload writer / ORCH-768 + ORCH-772/774 corpus replays / enrichment + map_ids | 54 / 22 / 56 / 123 passed |
| equivalence second fixture + canonical | 37 passed |
| suite2: SMOKE / golden seams batch, c011, stage8, quarantine | **511** / 2 / 8 / 4 / 24 passed |
| suite2: equivalence run_pathway / app-vs-service / default path (each alone) | 8 / 14 / 6 passed |
| suite2: vision / web | 370 + 1 skipped / 85 passed |

No existing test or fixture edited; no pin moved. Earlier runs: `chain1` at `a6ce97de` failed (section 7), `f4`/`f5`/`f6`
focused rounds, `eq1` (the four equivalence files and ORCH-768 each alone, on the tree then committed as `20fe6d41`: 8 / 8 / 14 / 6 / 9 /
29 passed).

## 7. Dead ends and slips

- `80106dce`: the PWML A/B was already final, but the SBML A/B showed 5 right PathBank ids lost in json_to_sbml, all in
  runs whose PWML export fails (outside the audit): `CoA`, `p-coumaroyl-CoA`, `3-KDS`, `DHBP`, `DRL`. `a6ce97de` added
  the para and "-P" spellings and three reviewed rows.
- `a6ce97de` kept PathBank synonyms on every candidate (and read them in the exact-name query). The gate chain (`chain1`)
  failed: the four equivalence files missed recorded DB and LLM requests (the payload changed), and ORCH-768's
  sour-taste leg lost `H+` -> Hydrogen Ion (a right fallback id no corpus run had). `20fe6d41`: candidates as at base,
  synonyms local to `map_compound`, the PathBank short-name rule (covers H+, UDP, CoA; two reviewed rows dropped).
- The first SBML parity test put Isobiflorin's HMDB id on noreugenin's row; the id rule then confirmed the candidate by
  its own id. No stored row holds a fallback candidate's ids (A/B: none written at base); the test uses the real shape.
  A record id copied from the candidate would confirm it; question 2.
- `python -I` ignores PYTHONPATH: the analysis scripts put the tree on `sys.path` themselves.
- Analysis scripts (`eval18.py`, `eval_relaxed.py`, `sbml_extra.py`, `fb_rows.py`, the A/B diffs) ran outside the queue:
  they read saved JSON only (no tests, no replay, no DB).
- **Rule slip:** one Bash command started with `python -I -X utf8 - < /dev/null` (the FIRST RULE pattern) before writing
  an edit script; it waited on stdin and was stopped by its task id after two minutes. No python process was left
  (checked by command line). No file was changed by it.
- A queued live leg (`vis18-live-furo`) was cancelled before it got the lock, because the code it would have run was
  replaced; its orphaned queue shell (my own PID 503404 and children) was ended by PID.

## 8. Open questions (product owner)

1. **The pre-freeze copy of the fallback is unchanged.** `pwml/compound_resolution.py::_first_nonempty` (a verbatim copy
   of the IR helper) still reads `candidates[0]`. The pre-freeze projection and the legacy-id stamping use it, so a
   payload still carries an unconfirmed fallback id on the row (`db_status: legacy_id_unverified`), as every stored
   payload does; the PWML writer and both SBML exporters refuse it, so no PWML or SBML writes it. But (review F6) two
   readers of the payload show it: the review view (`app/reaction_evidence.py:513`) and the vision payload
   (`vision/payload.py:68`) read `pathbank_compound_id`, so the web review page shows 21430 for noreugenin while the
   PWML omits it. Options:
   (a) leave it (done in this branch): outputs are right; the review view can disagree with the PWML. Cost: none.
   (b) the two readers ask `compound_id_guards.compound_id_guard(row).refused` (or `clean_compound_row`) before
       showing the id: the view and the PWML agree. Cost: about 10 lines in `app/` and `vision/` (outside this task's
       boundary) plus their tests; no biology change.
   (c) gate the pre-freeze copy too, so the payload never holds the id: an unconfirmed row then skips the legacy path
       and goes to the D-028 database resolver, which may rename it or admit another id. A live behaviour change the
       stored corpus cannot measure. Cost: one line plus a live A/B of several papers.
   Recommendation: (b) as a small follow-up; (c) only with its own live A/B.
2. **PathBank's own synonyms are sometimes wrong, and the export-time check now uses them** (review round 1).
   Menadione (1260) lists "Menaquinone" (refused by the reviewed `different` row; the rules alone would confirm it);
   Coenzyme A (1099) lists "Propionyl coa", "Propionyl coenzyme a", "Acetoacetyl coenzyme a sodium salt", so a
   fallback whose top candidate is 1099 for "propionyl-CoA" would be confirmed. That needs an ambiguous mapping first
   (an exact "Propionyl-CoA" row exists and wins), and the base wrote the top candidate unconfirmed in any case: no
   regression. A record id copied from the candidate itself would also confirm it (no stored row does this). Options:
   (a) add `different` rows as errors are found (done for menaquinone). Cost: an eye check per case.
   (b) a synonym confirms only when no other PathBank row has it as its name (built into the name list by the refresh
       command). Cost: about half a day plus an A/B.
   Recommendation: (a); (b) if the PO wants it hardened.
3. **Synonyms at export time: done in review round 1 (option c of round 0).** Candidates stay as at base; the export-time
   check reads PathBank's names from `data/pathbank_compound_names.json.gz` (3.6 MB, 267,523 rows, built by
   `python -m t2pw.mapping.refresh_pathbank_names`, one read-only SELECT; this copy was built offline from VIS-13's
   saved SELECT of 2026-11-30). Open part: the file must be refreshed when PathBank changes (like
   `pathbank_short_names.json`); a missing file refuses what only a synonym confirms (no wrong id). Option: add both
   refreshes to the deploy checklist. Cost: none in code.
4. **Doubtful ids now refused.** 4 doubtful fallback ids are refused in the PWML (DMK x2 -> demethylmenaquinone-7,
   cardiolipin -> CL(18:1)4, oxime -> pyruvatoxime) and 2 in SBML only (cardiolipin, ceramide-1-phosphate):
   representative forms (one chain length / one molecular species for a class) or a different oxime. Kept as at base:
   `demethylmenaquinone (DMK)`, `LPS`, `PMEA` (PathBank lists the name; PMEA -> adefovir dipivoxil is arguably wrong,
   PMEA is adefovir itself). Options: (a) accept (done; the no-regression rule allows removing doubtful ids);
   (b) a `different` row for PMEA -> 9193; (c) `same` rows for representative forms the PO wants kept. Cost: one row
   each. Recommendation: (a) plus (b).
5. **Relaxed-fuzzy gate in `map_compound`: removed from this branch (review F2), now a follow-up task.** Round 0 also
   stopped `map_compound` mapping a 0.74-0.9 fuzzy top candidate that nothing confirms. That changes live mapping,
   which the stored replay cannot see (a refused match falls through to ChEBI / KEGG; on the tracked id cache it would
   refuse coumaryl alcohol x2 and SEPHCHC, which are right). It was never measured live: the live A/B did not run
   (section 5). Follow-up: the same gate (with the row's synonyms held locally) on its own branch, with its own live
   A/B over papers whose mapping hits relaxed matches. Cost: about half a day plus the live runs.
6. **Structure evidence is thin.** The InChIKey rule is in place, but neither payload records nor candidates hold an
   InChIKey (0 corpus cases); formula is not used alone (isomers). Option: copy ChEBI's InChIKey into the payload in
   the final-payload fill (`service/`, outside this boundary) and add `moldb_inchikey` to the name list, so structure
   could confirm what names cannot (`phosphoribosylamine`). Cost: about 2 hours plus a live A/B; it changes the
   payload, so the equivalence fixtures move.

## 9. Review round 1 fixes (verdict CHANGES_REQUESTED; code commit `0b01c5df`)

Review: `C:/t/rev-vis18-out/REVIEW.md` (ws-reviewer, opus). Where this section and sections 1-8 differ, this section
holds; section 8 is updated in place.

**F1 [blocking]: 0 right lost was in-sample (7 of 24 right compounds kept only by reviewed rows; aKG / S1P refused).**
- The export-time check now reads PathBank's own names (name + synonyms) for the candidate's id from
  `data/pathbank_compound_names.json.gz` (new, 3.6 MB, 267,523 rows, 992,911 comparison forms, names up to 80
  characters). It is built by the new maintainer command `python -m t2pw.mapping.refresh_pathbank_names`: one
  read-only SELECT (`SELECT id, name, synonyms FROM compounds`), fails closed on a query error, no rows or a shrink
  below 90 %. This copy was built offline with the same `build()` from VIS-13's saved read-only SELECT of 2026-11-30
  (`scripts/build_names_offline.py`); no DB call in this round. Candidates and `mapping_meta` stay exactly as at base
  (no prompt or fixture change). A missing / unreadable file: one warning, PathBank synonyms not used (fewer ids,
  never a wrong one; pinned by a test). A DB lookup at confirm time was not used: the replays and the recorded
  equivalence fixtures run with no DB, and an unrecorded query fails them.
- The short-name rule now is the writer's VIS-13/16 keep rule: the short name is one of the row's own names, or the
  row is curated; never `wrong_short_name`. aKG -> 134 and S1P -> 188 are kept; G6P -> 969 and MK are refused (tests).
- **Rules alone (reviewed rows disabled), the 83 corpus fallback records** (`audit/eval18b_rules_only.txt`):

  | | right | wrong | doubtful |
  |---|---:|---:|---:|
  | base: written | 56 | 20 (3 already refused by VIS-13) | 7 |
  | head, rules alone: kept | **55** (name 32, PathBank synonym 22, ids 1) | 1 (menaquinone (MK) -> menadione, PathBank synonym) | 3 |
  | head, with the reviewed rows: kept | **56** | **0** | 3 (as at base) |

  The rules alone keep 23 of the 24 right compounds. The one they cannot reach is `phosphoribosylamine` -> 882
  (PathBank lists it only with its locant, "5-phosphoribosylamine"; dropping a locant is unsafe in general). The one
  wrong id they confirm is `menaquinone` -> menadione (PathBank's own synonym error). **The reviewed rows are now
  exactly these two** (`data/compound_confirmations.json`: 1 `same`, 1 `different`); the other seven `same` rows are
  removed (PathBank synonyms now reach them). The three doubtful ids kept are kept as at base
  (`demethylmenaquinone (DMK)`, `LPS`, `PMEA`).

**F2 [blocking]: relaxed-fuzzy gate in `map_compound`.** Removed: `src/t2pw/mapping/map_ids.py` is byte-identical to
base `9c559e30`, and its test case is gone. The export-time check does not depend on it. Follow-up task in section 8
question 5.

**F3:** "alpha-" = "2-" and "keto" = "oxo" apply only to carboxylic acid / carboxylate names, not to phosphate,
sulfate, nitrate, carbonate, borate or silicate esters. Test: alpha-ketoglutarate = 2-oxoglutarate;
alpha-glycerophosphate != 2-glycerophosphate (both ways).

**F4:** synonyms are split on ";" and "|"; a row that uses ", " as its separator is split there only when every part
is a whole name (no bare locant, no part ending in "-" or starting with "(", no "ester" / "salt" / "hydrate" / "ion" /
"form" / "isomer" qualifier). Tests: "Butyric acid, 2-methyl-, (s)-", "L-threitol, 1, 4-bis(...)" and "Benzoate,
benzyl ester" stay whole, so butyrate, L-threitol and benzoate do not confirm (S)-2-methylbutanoate, treosulfan or
benzyl benzoate; "Ketopantoate, 2-ketopantoate" is split.

**F5 (known limit):** the name comparison (moved verbatim from the VIS-9 writer code) accepts a stereo descriptor
stated on one side only: `serine` confirms D-serine, while `(S)-malate` vs `L-malic acid` is refused (different
descriptors). Not a regression (base wrote the candidate unconfirmed); noted in the module docstring.

**F6:** added to section 8 question 1 (the review view and the vision payload read the unconfirmed id from the
payload).

**F7:** section 8 question 5 corrected: the relaxed-fuzzy gate was never measured live (section 5: the live A/B did not
run).

**Stored A/B, re-run** (head `git archive 0b01c5df`, base unchanged; queued `ab4`, BW_EXIT 0, 0 survivors):

| PWML, 97 corpus + 9 showcases | files | identical | differ | ids removed | added | changed | unexplained lines |
|---|---:|---:|---:|---:|---:|---:|---:|
| base `9c559e30` vs head `0b01c5df` | 106 | 90 | 16 | **21** | **0** | **0** | **0** |

21 PathBank ids removed: **17 audit-wrong** (as in section 4) and **4 doubtful** (DMK x2 -> demethylmenaquinone-7,
cardiolipin, oxime); **0 right**. Element counts equal in all 106 files. **Ambiguous bucket: 78 right / 17 wrong / 7
doubtful -> 78 / 0 / 3.** SBML (322 files): 0 species / reaction changes; only json_to_sbml's PathBank species id of
26 refused compounds changes (19 are the PWML's; the 7 SBML-only ones are the 5 wrong + 2 doubtful of
`ab/sbml_only_verdicts.json`); 0 right.

**Gates** (`chain3`, one queued hold, clean tree at `0b01c5df`, `git status` empty before and after, `logs/chain3.log`,
**BW_EXIT=0, FINAL SURVIVING COUNT 0**): VIS-18 + related 175; all `test_pwml_*` 466; render 54; final-payload writer
22; corpus replays (ORCH-768/772/774) 56; enrichment + map_ids 123; equivalence second fixture + canonical 37; suite2:
SMOKE **511**, golden seams **2 / 8 / 4 / 24**, equivalence **8 / 14 / 6** (each alone), vision **370 + 1 skipped**, web
**85**. VIS-18 test file now 37 tests. No existing test or fixture edited. The round's first focused run (`r1f1`, 182
passed) waited about 30 minutes on the 4 GB RAM floor.

**Live A/B:** still not run (section 5); the export-time change is now independent of mapping, so the stored replays
and the recorded-live-run fixtures exercise the whole changed path. The live A/B stays a follow-up for question 5.


## 10. Review verdict and merge (orchestrator, 2026-12-01)

- Review round 1 (ws-reviewer opus/high, head `d427c1f5`): CHANGES_REQUESTED. F1 blocking (0 right lost proven only on the corpus the reviewed rows came from; VIS-13 curated exception dropped), F2 blocking (relaxed-fuzzy gate in `map_compound` changes live mapping unseen by the replay), notes F3-F7. Review copy: `C:/t/rev-vis18-out/REVIEW.md`.
- Review round 2 (same reviewer, head `3ab3d837`, code `0b01c5df`): **APPROVE WITH NOTES**. F1-F7 resolved. The reviewer rebuilt `data/pathbank_compound_names.json.gz` with the committed `build()` and got an equal file (267,523 ids from the full 276,783-row SELECT; no credentials; a reference snapshot, not a cache). It re-ran the rules-alone evaluation (55/56 right kept; the two reviewed rows cover exactly the two remaining cases) and re-joined the 21 PWML removals to the VIS-13 audit (17 wrong, 4 doubtful, 0 right). Notes, all non-regressions (the base wrote these candidates unchecked):
  - N1: `split_synonyms` still splits a few inverted CAS-style names (about 5 wrong pieces across PathBank).
  - N2: a stereo prefix on our side only matches a PathBank synonym without one (D-alanine confirms L-Alanine via "Alanine").
  - N3: PathBank synonym errors confirm wrong compounds (propionyl-CoA -> Coenzyme A); 46,089 name keys belong to more than one id. Q2(b).
  - N4: lines 16 and 74 of this doc still describe the removed resolver gate.
  Review copy: `C:/t/rev-vis18-out/REVIEW-r2.md`.
- **Merged** as `ef0c8c65` (`--no-ff` of `3ab3d837` onto `42e8fc5c`). The merge tree's code equals the tested tree `0b01c5df` (`git diff 0b01c5df ef0c8c65 -- . ':!docs'` is empty; only LEDGER rows differ), so chain3 stands for the merge: SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1, web 85, BW_EXIT 0, 0 survivors.
- Local server redeployed: `deploy/local` `a33ac197`, jobs idle first; home, search and `/pathbank/PW000001` 200.
- Follow-ups dispatched: VIS-20 (Q1 option (b): review view and vision payload use the guard). Still open: the relaxed-fuzzy gate as its own task with a live A/B (Q5); N1-N3; the live A/B of this change (blocked on RAM twice).
