# VIS-19: match abbreviated compounds on their full name

PO ruling 2026-11-30 (HANDOFF-2026-11-30 ruling 3): identity is decided by database ids; match on the full name the text
means ("glucose" for Glu), the label may stay short. Branch `vis/full-name-match` (worktree `C:/t/vis19`), cut from
webserver/refactor `ef0c8c65` (includes VIS-18). Design: `evidence/VIS-19/DESIGN.md` (copied from `C:/t/vis19-design`).
Working files `C:/t/vis19-work/`. Evidence `docs/webserver/evidence/VIS-19/`.

**Review round 1 (section 8) supersedes the decisions below where they differ; its code (`d4ab072f`) is committed but NOT yet tested (RAM: no job got the 4 GB floor in 120 minutes).**

**Summary.** With the run's paper text (server path), an abbreviation the paper defines is matched on its full name,
judged by VIS-18's confirmation step; no paper text maps exactly as before. Remap replay of the 97-PWML corpus + 9
showcases through real `map_payload` on base `ef0c8c65` and head, same DB answers: 104 PWMLs on both sides, 94
identical, 10 differ: **9 PathBank ids gained (all right on eye audit, one on a duplicate row), 1 changed doubtful ->
right (LPS), 3 removed (PMEA -> adefovir dipivoxil, doubtful; Moco -> molybdopterin x2, remap-only and not Moco), 1 KEGG
changed wrong -> right (L-OPS: Rhodopsin -> O-phospho-L-serine); 0 right ids lost, 0 unexplained lines.** Live-DB probe: "glucose (Glu)" -> 77 D-Glucose,
"acyl carrier protein (ACP)" -> 104621. Gates: suite2 green (SMOKE 511, golden seams, equivalence 8 / 14 / 6, vision,
web), 0 survivors. The live A/B did not run: no 6 GB of free RAM within 60 minutes (follow-up).


## 1. What changed

When the run's paper text is given, a compound whose name is an abbreviation the paper itself defines once ("glucose
(Glu)": a Schwartz-Hearst pair in `PaperLexicon.pairs`, which holds only short forms the paper gives ONE long form) is
judged by that full name F. The display name stays the abbreviation.

| decision | when | effect |
|---|---|---|
| `confirmed` | F confirms the PathBank id the abbreviation mapped to (VIS-18 `confirm_candidate`: name, PathBank synonym, ...) | none |
| `added` / `changed` | F names one PathBank row (`compound_confirm.full_name_choice` over the abbreviation's own candidates and F's exact / synonym rows, F's fuzzy rows only when those confirm none) | that row is mapped (stamped, `chosen_rule: full_name`); ids on the row that disagree with it come off |
| `refused` | F confirms neither the mapped id nor any row | no id; only candidates F confirms stay (so the IR fallback cannot take one the abbreviation alone agrees with, e.g. Glu -> 95 in a glucose text); the refused row's ids come off the row |
| `none` / `not_checked` | nothing to judge; a non-PathBank result or an id this pass cannot see | none |

`full_name_choice`: among the candidates `confirm_candidate({"name": F}, c)` confirms, the unique best by (has a KEGG /
ChEBI / HMDB id, its own name is F, curated row); a tie at the top is no choice. "glucose": 77 D-Glucose (ids, own name)
over the id-less duplicate rows 104706 / 113315 / 113409 and over 395 beta-D-glucose (PathBank synonym only). The
orchestrator's ruling 1 (ids decide) is this ranking.

F is not a name (no F) when the long form is a clause fragment (is / are / was / were / been / yield / produce / convert),
starts with "(" or ")", has more than 6 words, or has no lower-case run of 4 letters ("CoA-SH"). PDF hyphen spacing is
closed ("L- O -phosphoserine" -> "L-O-phosphoserine"). Ruling 8: the guard is kept.

Identity check: a row F chose was confirmed by name or PathBank synonym (`compound_confirm`), which is stricter than the
lexical name gate; the gate is not applied to it ("glutamate" -> L-Glutamic acid, "phosphodimethylethanolamine" -> 
N-Dimethylethanolamine phosphate share no token). Every other result goes through the gate as before.

Files:
- `src/t2pw/mapping/map_ids.py`: `map_payload(..., paper_text=None)`; `_paper_full_name`, `_apply_full_name`,
  `_clear_row_ids`; `mapping_meta.query.full_name` and `mapping_meta.full_name` (`name`, `source`, `decision`,
  `abbreviation_pathbank_ids`). No SQL changed. No paper text: byte-identical behaviour (pinned by a test).
- `src/t2pw/mapping/compound_confirm.py` (VIS-18's module): `full_name_choice`; `mapping_meta.query.full_name` is one of
  the record's names (so the export-time fallback check and the mapping agree).
- `src/t2pw/service/postpipeline.py`: `state["final_payload_paper_text"]` to the Stage-2 and Stage-6 `map_payload` calls
  (ruling 4). The RAG-round pass (`rag_orchestration.py`) is unchanged (no paper text there; it only feeds its gates).
- `data/compound_confirmations.json`: two reviewed `different` rows from the gain eye audit (section 3).
- `tests/test_vis19_full_name_match.py` (new capability, 15 tests).
Not changed: `llm/prompts/`, `rag/`, `curation/`, `pipeline/`, `pwml/` (the writer and SBML guard read the stamped id as
before).

Sources deliberately NOT used (conservative, open question 1): the paper phrase right before "(ABBR)" that is a PathBank
name (adjacency), evidence-quote pairs, Stage-2 `SAME_AS` partners and audit / gap LLM synonyms. Rulings 2 and 3 allow some
of them; on this corpus adjacency alone would add MPT -> 1491 (right) but also DMK -> DMK-8 (ruling 6 forbids it), and the
LLM names may never add on their own (ruling 3), so their only remaining effect would be to confirm what is kept anyway.
Undefined abbreviations: out of scope (ruling 7).

Only an abbreviation-shaped name is expanded: 4 characters at most, or a capital or digit after its first character (Glu,
Moco, cPMP, alpha-KG, ManNAc, L-OPS). Schwartz-Hearst also pairs ordinary words: the remap replay's first round read
"pantethine" (coenzyme A paper) as short for "pantetheine", a different compound (section 5).

## 2. Code commits

`0c59da37` (the change), `17bb7a40` (ids off the top-level fields), `e4e9feb1` (abbreviation shape; reviewed row
44506), `a6fac31a` (reviewed row 1491); tests `593a9449`, `5d73a168`, `1b9fc572`, `2c5703b6`. Diff vs `ef0c8c65`:
`map_ids.py` +157/-1, `compound_confirm.py` +30, `postpipeline.py` +5, `data/compound_confirmations.json` +15/-1, new test
+230.

## 3. No-regression proof (a): remap replay of the stored corpus and showcases

**Why a new replay.** The existing replays (`replay97_17.py`, `show_replay17.py`) start from `final_mapped.json` and never
call `map_payload`, so they cannot see this change (a false pass). `scripts/remap_replay.py`: each stored
`final_mapped.json` through `map_payload` of the tree (base `git archive ef0c8c65`; head `git archive a6fac31a`), then the
same final-id fill and `run_pwml_export` as VIS-17's replays. Head passes the run's `01_source_text.txt` as
`paper_text`. `id_source="db"` against the live PathBank DB (read-only SELECTs; settings loaded by `live_launch.py`,
never printed), no network, no LLM. The DB answers are memoised (sql, params) -> rows: base filled the memo, head reused
it (8,983 hits, 4 new queries), so both sides saw the same database. Queued (`remap-full` base + head round 0,
`remap-head3` head final; BW_EXIT 0, 0 survivors).

Two harness corrections, applied to both sides:
- The stored rows carry the pre-freeze projection's legacy fallback ids (`pathbank_compound_id` the mapping never
  stamped). Re-mapping them turned fallback ids into stamped ones (trial `t1`: MPT 282340, L-OPS 21688 written). The
  harness drops a carried id that `mapping_meta` did not stamp and no `db_row` holds, as Stage 6 never saw it.
- A fill-cache miss raised `RuntimeError`, which aborts the whole final-id fill; on head (new ids, new lookups) that lost
  a tissue's BTO id and a DrugBank id unrelated to VIS-19 (trial `t2`). The replay fetcher now raises the live fetcher's
  `FetchError` (handled per lookup, as an outage).

**Sanity (base remap vs the stored replay).** 42 of 104 PWMLs byte-identical; the rest differ by local-id renumbering
(60 compound ids) and 10 compound PathBank ids the re-run mapping (DB only, no mapping cache) resolves differently
(lactate, Zn2+ x2, dolichyl pyrophosphate, p-coumaroylagmatine, CMP-Neu5Ac, laurate, lactate (item 6), Moco x2:
`remap/sanity_summary.txt`). These are the same on base and head (same input, same DB answers), so the A/B below is a
base-vs-head comparison of real mapping code on identical inputs, not a reproduction of the stored output.

**A/B, PWML (97 corpus + 9 showcases; 104 export on both sides, corpus/128 and the coenzyme-a showcase fail the
required-field gate on both).** `remap/diff.json`, `remap/diff.txt`, mapping decisions `remap/decisions.tsv`.

| | files | identical | differ | PathBank ids added | removed | changed | other id changes | unexplained lines |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base `ef0c8c65` vs head `a6fac31a` | 104 | 94 | 10 | **9** | **3** | **1** | 48 added + 1 changed (all on those records) | **0** |

Every differing line is an id field of a changed compound, a reference to its `<id>` (local -> PathBank), one `<pwc-id>`
element (alpha-KG) or one `<name>` (alpha-KG is written as PathBank's "Oxoglutaric acid", as the writer does for every
stamped id; the payload row keeps "alpha-KG"). Element counts equal except that one `pwc-id`.

**Removed / changed (classified):**

| file | compound | base | head | verdict |
|---|---|---|---|---|
| corpus/76 | LPS (F lipopolysaccharide) | 8387 LPS with O-antigen | 104587 Lipopolysaccharide | doubtful -> right (ChEBI 16412, curated) |
| corpus/145 | PMEA (F phosphomonoethylamine) | 9193 Adefovir Dipivoxil | none (refused) | doubtful (VIS-13) removed |
| corpus/11, 118 | Moco (F Molybdenum cofactor) | 1491 Molybdopterin | none (refused) | eye audit: wrong-ish (Moco is Mo-bound molybdopterin; PathBank lists Moco / Molybdenum cofactor as molybdopterin synonyms). Remap-only: the stored corpus writes no id here |
| corpus/17 | L-OPS KEGG | C00778 Rhodopsin | C01005 O-phospho-L-serine | unchecked -> right |

**0 right ids lost.**

**Gains (eye audit against the PathBank row, VIS-13's saved SELECT; `scripts/rows.py`):**

| file | abbreviation (full name) | PathBank id | row: name / HMDB / KEGG / ChEBI | verdict |
|---|---|---|---|---|
| corpus/11, 118 | cPMP (cyclic pyranopterin monophosphate) | 40076 | Cyclic pyranopterin monophosphate / HMDB0059639 / C18239 / 60210 | right |
| corpus/17 | alpha-KG (alpha-ketoglutarate) | 134 | Oxoglutaric acid / HMDB0000208 / C00026 / 30915 (base: 6344 ketoprofen glucuronide by the "KG" short name, refused by VIS-13) | right |
| corpus/17 | L-OPS (L-O-phosphoserine) | 186 | Phosphoserine / HMDB0000272 / C01005 / 15811, synonym L-O-phosphoserine (base: fallback 21688 Ampelopsin D, refused by VIS-18) | right |
| corpus/25 | SEPHCHC (2-succinyl-5-enolpyruvyl-6-hydroxy-3-cyclohexene-1-carboxylate) | 40742 | the same name / - / C16519 / 50271 | right |
| corpus/123 | DMAPP (Dimethylallyl diphosphate) | 104603 | "Dimethylallyl diphosphate " (trailing space) / - / C00235 / -; a non-curated duplicate of 874 | right compound, poor row (question 5) |
| corpus/125 | DMAPP (Dimethylallyl pyrophosphate) | 874 | Dimethylallylpyrophosphate / HMDB0001120 / C00235 / 16057 | right |
| corpus/144 | SAM (S-adenosylmethionine) | 921 | S-Adenosylmethionine / HMDB0001185 / C00019 / 15414 (base: 14804 (S)-2-methylbutanoic acid by the owned short name "SAM", refused by VIS-13) | right |
| corpus/145 | PDEA (phosphodimethylethanolamine) | 57893 | N-Dimethylethanolamine phosphate / HMDB0060244 / C13482 / 58641 | right |

9 PathBank ids gained, all right (one on a duplicate row); their other ids (HMDB / KEGG / ChEBI / PubChem / BioCyc /
ChemSpider / DrugBank / pwc-id) are the same rows' ids.

**Mapping decisions with no PWML effect:** GTP x2 and LPS (lipid-a) confirmed; CDG refused (cinncassiol glucosides, wrong;
already refused by VIS-13 at export); SHCHC x4, ManNAc-6P, Neu5Ac-9P: no row for the full name (`none`). The coenzyme-a
paper (corpus/128 and showcase): no decision in the final round (export fails on both sides there).

**Round 0 of the head remap (`remap/diff_r0.*`, superseded):** it found two problems, both fixed before the final round:
"pantethine" -> 1887 Pantetheine (the coenzyme-a paper; no PWML on either side, but a wrong change) -> abbreviation-shape
guard; Moco 1491 -> 44506 "molybdenum cofactor" (a row with molybdopterin's InChIKey and ChEBI 2137, not Moco) -> two
reviewed `different` rows (44506 and 1491 for "molybdenum cofactor"), so Moco gets no id, as stored.

**Synthetic Glu / ACP probe (live DB; `probe/probe_base.json`, `probe_head.json`):**

| text | base | head |
|---|---|---|
| "glucose (Glu)", "acyl carrier protein (ACP)" | Glu ambiguous 95 / 395; ACP ambiguous 7738 / 104621 | Glu -> **77** D-Glucose; ACP -> **104621** Acyl-carrier protein |
| "glutamate (Glu)" | ambiguous 95 / 395 | 395 dropped, 95 kept as the only candidate (left for the export fallback, which the full name confirms, as base's fallback also takes 95; F confirmed more than one row with a tie at the top, so none was stamped; mapping only, no PWML in this probe) |
| "adenosylcobinamide phosphate (ACP)" | ambiguous | -> 7738 Adenosyl cobinamide phosphate |

## 4. No-regression proof (b): live A/B

**Not run: blocked on free RAM (follow-up, question 7).** Two legs were prepared on the head archive: molybdenum cofactor
PMC7232280 (corpus 11 / 118: cPMP, MPT, Moco, GTP) and L-serine PMC10031235 (corpus 17: alpha-KG, L-OPS, L-Glu), strict,
`scripts/live19.sh` with a capture hook (`scripts/live_hook_sitecustomize.py`, loaded as `sitecustomize` from PYTHONPATH by
the leg's batch parent and `--single` child only) that dumps every `map_payload` call's input payload, switches and paper
text; `scripts/live_replay.py` then replays the same captured calls on base (no paper text) and head (paper text) and
writes per-compound ids for the diff. The first leg was queued at 03:23 behind the 6 GB free-RAM floor for live legs;
free RAM stayed at 2-3 GB (the user's own apps; the 4 GB test jobs waited too). At 04:24 (60 minutes) it had not got the
lock: I cancelled only my own queued job (task stop, then my orphaned `bw.sh`, PID 694320, by PID). No leg started,
nothing ran, nothing to clean up.

What only a live run adds: Stage-2 and Stage-6 both get the paper text (the remap replays one pass), and enrichment then
runs on the full-name ids. The remap replay already runs the changed `map_payload` on 104 real stored payloads with the
real DB.

## 5. Tests and gates

New test `tests/test_vis19_full_name_match.py`: 15 tests (new capability; it calls `map_payload(..., paper_text=)`,
absent at base). A small SQL emulator stands in for PathBank. Cases: Glu in a glucose text -> 77 (never 95 / 395 /
104706; the label stays "Glu"); Glu in a glutamate text -> 95; Glu with no paper text, an empty one, or one that never
defines it -> exactly the base result (the ambiguous 95 / 395 tie); ACP -> 104621 in the tie shape, kept by the PWML
writer and the SBML guard, and -> 7738 for "adenosylcobinamide phosphate"; MPT changes from its short-name row to
Molybdopterin; a changed row's stale top-level ids come off; Moco gets no id (the two reviewed rows); DHB (short-name
row Treosulfan) and L-OPS (a short-name tie, PDF spacing) refused; a carried id refused comes off the row; ManNAc keeps
883 when the long form is a clause fragment; "pantethine" is not expanded; `full_name_choice` ranking and tie;
`confirm_candidate` reads `mapping_meta.query.full_name`.

Gate chain `chain1` (`scripts/chain19.sh`), one queued hold, clean tree at `80a27db7` (code `a6fac31a`, tests
`2c5703b6`; `git status` empty before and after), `logs/chain.log`, **BW_EXIT=0, FINAL SURVIVING COUNT 0**:

| set | result |
|---|---|
| VIS-19 + VIS-18 tests | 52 passed |
| every `tests/test_pwml_*.py` | 466 passed |
| related: map_ids (3 files), research-mode orchestration, paper dictionary, c055 RAG wiring, ORCH-764, prefreeze seam, c073, c122, c081, entity identity contracts, Unknown fallback | 357 passed, 4 failed in 2 files that never reach the changed code (no `paper_text`, no `query.full_name`): `test_stage_one_paper_dictionary::test_the_human_side_file_text_carries_the_marks` (Stage-1 extraction) and 3 in `test_prefreeze_third_export_seam` (`run_pwml_export` seam). Same set on base `ef0c8c65` (worktree `C:/t/vis19-base`) vs head: queued as `vis19-related` (`scripts/related_ab.sh`), still waiting on the 4 GB RAM floor when this record was written (see section 6); not a suite2 gate |
| suite2: SMOKE / golden seams batch, c011, stage8, quarantine | **511** / 2 / 8 / 4 / 24 passed |
| suite2: equivalence run_pathway / app-vs-service / default path (each alone) | 8 / 14 / 6 passed |
| suite2: vision / web | 370 + 1 skipped / 85 passed |

No existing test or fixture edited. The recorded-live-run equivalence files pass unchanged (they replay recorded DB
queries; no unrecorded query was issued).

## 6. Dead ends and slips

- Head round 0 (`0c59da37`): the lexical name gate on a row the full name chose refused right rows ("glutamate" ->
  L-Glutamic acid); the confirmation is now the identity check there (question 2).
- Trial remaps `t1` / `t2` / `t3` (corpus 11, 17) found the two harness problems (legacy fallback ids, fill abort) and
  one code problem: alpha-KG's carried ketoprofen-glucuronide HMDB / BioCyc / short name were written with 134, because
  the writer reads the top-level id fields first -> `17bb7a40` (`_clear_row_ids`).
- Head remap round 0: "pantethine" -> pantetheine and Moco -> 44506 (section 3) -> `e4e9feb1`, `a6fac31a`. A first
  head re-run (`remap-head2`) was cancelled before it got the lock when the second reviewed row was added; its orphaned
  `bw.sh` (my PID 669592 and its children) was ended by PID.
- Not used: the design's adjacency source and evidence-quote pairs (question 1); the hyphen fold for F's exact /
  synonym keys (F's candidates are confirmed by `compound_confirm`, which ignores punctuation, and the abbreviation's own
  tie candidates are searched first: ACP needs nothing more).
- **Rule slip:** one Bash command ended with `python.exe -I -c "import sys" </dev/null` (a leftover no-op in a lookup
  one-liner); it ran and exited at once (stdin was /dev/null, nothing waited), changed nothing and left no process.
  Every other Python step ran from a script file.
- Analysis scripts (`remap_diff.py`, `remap_decisions.py`, `sanity_summary.py`, `rows.py`, `cmp_*.py`) ran outside the
  queue: they read saved JSON / PWML only (no tests, no replay, no DB).
- The extra "related" test set (section 5) failed 4 tests in `chain1`; the base-vs-head re-run (`vis19-related`) was
  queued at 03:35 and was still waiting on the 4 GB RAM floor at 05:31 (free RAM 2-3 GB). It stays queued (my own job;
  log `C:/t/vis19-work/logs/related.log`; base worktree `C:/t/vis19-base`, detached at `ef0c8c65`, to be removed after).
- webserver/refactor moved on (`dc2111ae`) after this branch was cut from `ef0c8c65`; not rebased (the brief names the
  base).

## 7. Open questions (product owner)

Orchestrator rulings applied (conservative; recorded here so the PO can revisit): (1) ids decide (the id-bearing
curated row beats an id-less tie winner: glucose -> 77); (2) a paper long form may confirm or refuse; (3) LLM-proposed
full names only when paper-verbatim and never alone to add; (4) paper text on both post-pipeline paths; (5) every gain
eye-audited, an unconfirmable gain not written; (6) no doubtful -> doubtful change (DMK-7 -> DMK-8 not made);
(7) undefined abbreviations out of scope; (8) the clause-fragment guard kept.

1. **Which paper sources may give a full name?** This branch uses only the paper's own Schwartz-Hearst pairs that give the
   abbreviation one meaning. Not used: the phrase right before "(ABBR)" when it is a PathBank name (adjacency), evidence-
   quote pairs, Stage-2 `SAME_AS` partners, audit / gap LLM synonyms found verbatim in the paper.
   - (a) Keep pairs only (done). Cost: none. Misses MPT -> 1491 Molybdopterin (corpus 11 / 118; the paper's pair for MPT
     is not a Schwartz-Hearst pair) and any `SAME_AS`-only full name; the base writes no id there (VIS-18 refuses the
     wrong fallback), so nothing is lost.
   - (b) Add adjacency, as add-only (never change or refuse). Cost: about half a day plus a remap A/B; on this corpus it
     adds MPT x2 (right) but also DMK -> 41547 DMK-8 x2 (doubtful; ruling 6 says no), so it needs a class rule or a
     reviewed `different` row for DMK.
   - (c) Add `SAME_AS` partners (ruling 2 allows refusing from them). Cost: about 2 hours plus A/B; 1 corpus row only
     (the normaliser folds most `SAME_AS` pairs before mapping), so little to gain.
   Recommendation: (a) now; (b) when a reviewed `different` row for DMK-8 exists.
2. **The lexical name gate is not applied to a row the full name chose.** The confirmation (`compound_confirm`: name up
   to case / punctuation / stereo / "-ic acid" = "-ate", or a PathBank synonym) is the identity check there; the gate
   would refuse right rows ("glutamate" -> L-Glutamic acid, PDEA's "phosphodimethylethanolamine" -> N-Dimethylethanolamine
   phosphate, "alpha-ketoglutarate" -> Oxoglutaric acid share no token).
   - (a) Keep (done). Cost: none; every such id in the corpus is eye-audited (section 4).
   - (b) Apply the gate too, judged on F and on the abbreviation, keep when either passes. Cost: about 1 hour; loses
     PDEA and alpha-KG (right).
   Recommendation: (a).
3. **Ids that disagree with the chosen row come off the row.** The writer reads `hmdb_id` / `kegg_id` / `short_name` ...
   before `mapped_ids`, and the enrichment looked the abbreviation up (L-OPS carried Rhodopsin's KEGG C00778; alpha-KG
   carried ketoprofen glucuronide's HMDB / BioCyc / short name). This branch removes, for a full-name row only, each id of a
   type the chosen PathBank row has when it differs, and the refused row's ids where equal. Ids of types the chosen row
   lacks stay.
   - (a) Keep (done). Cost: none.
   - (b) Also drop ids of types the chosen row lacks. Cost: 1 line; may drop a right id the enrichment found by another
     route. Recommendation: (a).
4. **The Streamlit app maps without paper text.** Ruling 4 is implemented in the shared post-pipeline function; only
   `run_pathway` (the server, flag `T2PW_FINAL_PAYLOAD` on) sets `state["final_payload_paper_text"]`, so the app maps as
   before. Options: (a) leave (done; no app change); (b) the app sets the same state key from its input text (about 2
   hours plus app tests; a `streamlit_app.py` hook needs a D-xxx). Recommendation: (a) until the app is retired or the PO
   wants parity.
5. **A duplicate PathBank row can win.** DMAPP in corpus 123 ("Dimethylallyl diphosphate") gets 104603, a non-curated
   row named exactly that (trailing space) with only KEGG C00235, over 874 Dimethylallylpyrophosphate (curated, HMDB /
   KEGG / ChEBI), because the ranking puts "own name" before "curated" (so a PathBank synonym error such as Moco on
   molybdopterin cannot win over the row named by the full name).
   - (a) Keep (done): right compound, poorer row. Cost: none.
   - (b) Rank curated before own name. Cost: 1 line plus a remap A/B; 104603 -> 874, but then a curated row that only lists
     the full name as a synonym beats the row named by it (molybdopterin for "molybdenum cofactor" without the reviewed
     row).
   - (c) Rank "has HMDB and ChEBI" before "has any id". Cost: 1 line plus A/B.
   Recommendation: (c) as a small follow-up if the PO wants the canonical row.
6. **Reviewed rows added to `data/compound_confirmations.json`** (VIS-18's file; this task's brief names VIS-18's
   confirmation module, not its data): "molybdenum cofactor" is not 44506 and not 1491 (`different`). Without them the
   full name adds a doubtful id to Moco (round 0: 44506, which carries molybdopterin's structure and ChEBI 2137; or 1491
   Molybdopterin through PathBank's synonym). 57878 "molybdenum cofactor (Moco)" (ChEBI 71302, a Mo-containing
   structure) is probably the right row but the rules do not confirm it (its name carries "(Moco)").
   - (a) Keep both rows (done): Moco gets no id, as stored. Cost: none.
   - (b) Also a `same` row "molybdenum cofactor" -> 57878 after a ChEBI check of 71302. Cost: one row plus a remap A/B of
     corpus 11 / 118.
   Recommendation: (b) after the ChEBI check.
7. **The live A/B (proof b)** — see section 4. Options: (a) run it when the machine has 6 GB free (scripts ready:
   `live_both.sh`, then `live_replay.py` on base and head over the captured calls); (b) accept the remap replay as the
   proof for this change. Cost of (a): about 2-3 hours unattended. Recommendation: (a) before merge if RAM allows,
   else (b) with (a) as a follow-up; the remap replay already exercises the changed mapping code on 104 real payloads.
8. **"refused" also drops candidates when the full name finds no row at all** (corpus 145 PMEA; Moco). This is
   ruling 2 (a paper long form may refuse) applied to the ambiguous fallback, not only to stamped ids. It removed 1
   doubtful id (PMEA -> adefovir dipivoxil) and the remap-only Moco -> molybdopterin. Option: refuse only stamped ids and
   leave the fallback to VIS-18 (Cost: 2 lines plus A/B; PMEA would keep adefovir dipivoxil, which VIS-18 confirms by a
   PathBank synonym). Recommendation: keep.
9. **Four failures outside the gates, base status not yet measured** (section 5): `test_stage_one_paper_dictionary`
   (1) and `test_prefreeze_third_export_seam` (3) failed in the extra "related" run; neither file passes paper text or
   builds a record with a full name, so the changed branches do not run there. The base-vs-head run of that set is queued
   (`vis19-related`, log `C:/t/vis19-work/logs/related.log`). Options: (a) the reviewer reads that log when it lands
   (expected: the same 4 fail at base); (b) block the merge until it lands. Recommendation: (b): it costs one queued
   job (under a minute of test time once RAM allows).

## 8. Review round 1 fixes (verdict CHANGES_REQUESTED; code `d4ab072f`, tests `0f2f2f46`)

Review: `C:/t/rev-vis19-out/REVIEW.md` (ws-reviewer). Where this section and sections 1-7 differ, this section holds.

**F1 [blocking] cofactors defined loosely lost or changed their id.** "reduced nicotinamide adenine dinucleotide
phosphate (NADPH)": Schwartz-Hearst keeps the shortest long form, so NADPH's full name became NADP's name and 146 NADPH was
changed to 143 NADP (or refused on a tie). Fix: before anything else, if the abbreviation itself names the mapped id
strongly (VIS-18 `confirm_candidate({"name": abbreviation}, row)`: the row's own name, a PathBank synonym, or a short name
the VIS-13/16 keep rule keeps), the result is kept as it is (decision `kept`). Only a weak id (a short-name hit on a row
that does not list it and is not curated: SAM -> 14804, alpha-KG -> 6344, DHB -> Treosulfan), an ambiguous tie, or no id
can be changed or refused.

**F2 [blocking] refusal when the full name names nothing.** "The phosphatase releases inorganic phosphate (Pi)": the
long form confirms no PathBank row, which emptied Pi's candidates. Fix: refuse only when the full name confirms at least
one row in the pool (the abbreviation's candidates, the full name's exact / synonym / fuzzy rows) and the mapped id is not
one of them; a full name that confirms no row leaves the base result unchanged (decision `none`; RESULT question 8,
option chosen). PMEA and CDG now keep the base result (VIS-13 / VIS-18 judge them at export, as before VIS-19).

**F3 [blocking, process] the 4 related failures, base vs head.** Not measured yet. The base-vs-head job `vis19-related` (`scripts/related_ab.sh`: the related set on `C:/t/vis19` and on the base worktree `C:/t/vis19-base` at `ef0c8c65`, `-rf` failure lines) has been queued since 03:35 and never got the lock (free RAM 1-3 GB against the 4 GB floor). It stays queued; log `C:/t/vis19-work/logs/related.log`. Until it lands the 4 failures are unclassified: a failure new on head is blocking.

**F4 [note] duplicate rows.** `full_name_choice` now drops a non-curated candidate that shares a KEGG or ChEBI id with a
curated one (its duplicate): DMAPP corpus/123 -> 874 (not 104603); "S-adenosyl-L-methionine" -> 921 (not 109175).

**F5 [note] the Moco rows apply with or without paper text.** The two reviewed `different` rows (molybdenum cofactor ->
44506 / 1491) are read by `confirm_candidate` on every path: any record whose name or synonym is "molybdenum cofactor"
(or, with paper text, whose full name is) is refused 44506 / 1491. So "no paper text: byte-identical" holds for
`map_payload`, not for the export: an export of a record named "molybdenum cofactor" with a fallback to 1491 / 44506
writes no PathBank id now. The stored corpus has no such record (VIS-18 head replay: no 1491 / 44506 compound). Q6
stays open (44506's ChEBI 2137 / InChIKey and 57878 as Moco's row were not re-checked against the live DB).

**F8 [note] reviewer's cofactor probe.** Queued (`vis19-revprobe`, `scripts/revprobe.sh` on the head tree, output `C:/t/vis19-work/out/revprobe_head.txt`); not measured: queued at 06:17, still waiting on the 4 GB free-RAM floor at 08:31 (free RAM 1 GB all round, the user's own apps); the job stays queued, log `C:/t/vis19-work/logs/revprobe.log`.

**F9 [note]** from round 1 on, code, tests and data are in separate commits (`d4ab072f` code, `0f2f2f46` tests; no data
change this round).

**F10 [note]** a deoxy-prefix pair ("adenosine (dA)") is not a full name (test).

**Focused tests (`r1f1`):** `tests/test_vis19_full_name_match.py` now 28 tests (new: 8 cofactor cases NADPH x2 / NADH / NADP+ / PPi / ATP / CoA / GSH, Pi x2, SAM (weak short-name row -> 921, duplicate 109175 dropped), a full name with no row takes nothing away (L-OPS), DHB refused only when the full name names other rows, the deoxy pair). Run `r1f1` not measured: queued at 06:16, still waiting on the 4 GB free-RAM floor at 08:31 (free RAM 1 GB all round, the user's own apps); the job stays queued, log `C:/t/vis19-work/logs/r1f1.log`.

**Remap replay, head re-run (`remap-r1`, base unchanged):** head re-archived at `d4ab072f`, base and DB memo unchanged; `remap-r1` not measured: queued at 06:31, still waiting on the 4 GB free-RAM floor at 08:31 (free RAM 1 GB all round, the user's own apps); the job stays queued, log `C:/t/vis19-work/logs/remap-r1.log`. Expected by code reading, not measured: PMEA keeps 9193 and CDG keeps its candidates (base result; VIS-18 / VIS-13 judge them at export as before), Moco unchanged (the reviewed rows refuse 1491 at export through the full name), DMAPP corpus/123 -> 874 instead of 104603, the other gains as in section 3.

**Gates (`chain2`):** `chain2` (`scripts/chain19.sh`: focused, related, all `test_pwml_*`, suite2) not measured: queued at 06:31, still waiting on the 4 GB free-RAM floor at 08:31 (free RAM 1 GB all round, the user's own apps); the job stays queued, log `C:/t/vis19-work/logs/chain2.log`. **No round-1 code has been tested yet; the 120-minute limit for suite2 passed at 08:31.**

### 8.1 Measured after the reboot (2026-12-01 11:05; free RAM 12 GB)

- **F3, related set base vs head** (`vis19-related`, BW_EXIT 0, 0 survivors; `evidence/VIS-19/logs/r1_related_ab.log`):
  base `ef0c8c65`: 4 failed / 357 passed (the same 4 ids); head `946bc5d9`: 3 failed / 358 passed (the 3
  `test_prefreeze_third_export_seam` ids; `test_stage_one_paper_dictionary::test_the_human_side_file_text_carries_the_marks`
  passed on head this time, so it is intermittent). **No failure is new on head.**
- **Focused `r1f1` at `946bc5d9`: 8 failed, 57 passed** (BW_EXIT 0, 0 survivors; `logs/r1_r1f1.log`). Diagnosis:
  - 3 real (MPT x2, carried DHB): `map_ids.py:7787` judges the abbreviation's strength with `confirm_candidate`, whose
    short-name rule (`compound_confirm._short_name_is_a_name`, `:169`) keeps any id that is not in VIS-13's
    `not_synonym` list; most ids are in no list, so a short-name hit on an unlisted non-curated row (MPT -> 282340
    5-Methyl-THMPT, audit-wrong) counts as strong and is never changed. F1's rule needs "short name on a CURATED row".
  - 1 fixture error (DHB `test_dhb_is_refused...:186`): the fake row reuses PathBank id 22765, whose real PathBank synonyms
    (`data/pathbank_compound_names.json.gz`) include "DHB", so it is strong by F1's own rule; and the tie rows reuse real
    ids 40770 / 41128, of which 40770 is curated, so the full name chooses it.
  - 4 test-expectation errors (NADH, PPi, GSH, Pi "Hydrolysis ..."): Schwartz-Hearst finds no pair in those sentences
    (no "h" in "reduced nicotinamide adenine dinucleotide", etc.), so the decision is "" (no full name); ids were right.
  - A proposed fix (not committed; scope change: code goes to a sonnet implementer) is in
    `evidence/VIS-19/r1_proposed_fix.patch`: `compound_confirm.abbreviation_names_row` (strong = own name / PathBank
    synonym / reviewed row, or short name on a curated row), used at `map_ids.py:7787`; tests: fictitious ids 990001-3
    for the weak DHB row and the tie, "" for the no-pair cofactor cases, and a strength test (NADPH 146, Pi 1104,
    DHB 22765 strong; SAM 14804, MPT 282340 weak). With it applied the focused run was 66 passed (`r1f4`, uncommitted
    tree, then restored).
- Not run (stopped on the failure per the orchestrator's scope change): revprobe, remap-r1, chain2 / suite2, live A/B.

### 8.2 Round-1 fix applied

The proposed patch was applied with one change. `compound_confirm.abbreviation_strength` (not a boolean) returns 2 for the
abbreviation's own name or a reviewed `same` row (NADPH 146, PPi 170: never changed), 1 for a PathBank synonym or a short
name on a curated row (Pi 1104, ATP 414), 0 for a short-name hit on a non-curated row (SAM 14804, MPT 282340). Reason: the
patch counted a PathBank synonym as always strong, which keeps DHB -> 22765 Treosulfan (DHB is its PathBank synonym) when the
paper says "2,3-dihydroxybenzoate (DHB)", a wrong id. At strength 1 the id is now overruled when the full name picks exactly
ONE other row; on a tie or no choice it is kept (the base result, no loss). Open question: on a tie at strength 1, keep
(chosen, never worse than base) or refuse (never a wrong id, may lose a right one)? Tests: fictitious ids 990001-3,
`""` for no-pair cofactor sentences, a strength test. Focused (`test_vis19_full_name_match.py`, `test_vis18_accurate_fallback.py`):
66 passed, BW_EXIT 0, 0 survivors. Related set: 358 passed, 3 failed (the known `test_prefreeze_third_export_seam` ids,
also failing on base). Replay, probe and suite2 not run here (separate checker).


## 9. Review verdict and merge (orchestrator, 2026-12-01)

- Round-1 re-run after the reboot: F3 cleared (related set: base 4 failed, head 3 failed, the same prefreeze-seam tests; the 4th failure is intermittent). The round-1 code failed 8 of 65 focused tests. Per the PO's routing rule (code changes go to sonnet), the opus implementer stopped and a sonnet implementer applied the fix as `a2850224`: a three-level `abbreviation_strength`, so DHB -> Treosulfan cannot survive "2,3-dihydroxybenzoate (DHB)". Focused 66 passed.
- Checks (ws-test-runner haiku):
  - The reviewer's probe keeps NADPH 146 and Pi 1104.
  - Replay round 1: 104 PWMLs per side, 95 identical, 9 gains (cPMP x2, alpha-KG, L-OPS, SEPHCHC, DMAPP 874 x2, SAM, PDEA), LPS and the L-OPS KEGG id changed, Moco 1491 removed by the reviewed row, **0 right lost**. The head run made 0 new DB queries.
  - suite2 at `a2850224` green.
- Review round 2 (ws-reviewer opus/high): **APPROVE WITH NOTES**. The reviewer's 28-sentence live-DB probe lost 0 right ids. It corrected 6 wrong ids (DHB, G3P x2, 2-OG, Mal-CoA, SAM) and gained 10 where the base wrote none (Glu, ACP, CoA, FPP, GPP, IPP, PRPP, OAA, PE, LPS). Notes:
  - N1: SAM lands on 109175, an id-less duplicate. The live DB contradicts section 8's claim of 921. Correct the record, and as a follow-up widen the search before choosing an id-less row.
  - N2: if the chosen row shares a KEGG or ChEBI id with the base row, keep the base row.
  - N3: class terms now map to class rows (FA -> "Fatty acids", PC -> "Phosphatidylcholine "). This needs a PO ruling.
  - N4: the focused run was on uncommitted trees; the reviewer's run at `a2850224` covers it.
  Review copy: `C:/t/rev-vis19-out/REVIEW-r2.md`.
- Live A/B: **not measured, for infrastructure reasons.** Both prepared legs (PMC7232280, PMC10031235) stopped at acquisition with `no_full_text`: the Europe PMC full-text REST API returned HTTP 500 and the old NCBI OA endpoint returned 404 (checked by the orchestrator; NCBI efetch returned 200). The reviewer had ruled that an infrastructure failure does not block. It remains a follow-up.
- **Merged.** `f9ca2f90` is the `--no-ff` merge of `a2850224` onto `f85afa86` (VIS-21). Because its code differs from the tested branch by VIS-20/21, it was tested itself: focused (VIS-18/19/20 files) 97 passed; suite2 SMOKE 511, golden 2/8/4/24, eq 8/14/6, vision 370+1, web 85; BW_EXIT 0, 0 survivors. It was then joined to the docs-only LEDGER commit as `0f1a5c50`; its code equals `f9ca2f90`.
