# VIS-16: close the curated-row loophole in the VIS-13 short-name rule

PO ruling (2026-11-30): "we need to fix the wrong mapping ID for sure". Branch `vis/curated-short-names`, worktree
`C:/t/vis16`, cut from webserver/refactor `3506f92e`. Code commit `5a8bcb94` (`pwml/writer.py`,
`mapping/refresh_short_names.py`, `data/pathbank_short_names.json`, new test). Working files `C:/t/vis16-work/`.
Evidence `docs/webserver/evidence/VIS-16/`.

**Summary.** VIS-13 exempted PathBank rows drawn in curated pathways *before* its owned / tie checks, so `G6P`,
`F6P`, `Glu` and `MAG` still got a wrong compound's id. An eye audit of the 260 curated rows that are owned or shared
(46 owned + 252 shared, 38 both) plus the curated rows behind common abbreviations found 23 right, 35 wrong, 202
ambiguous labels in the 260, and 6 right / 11 wrong outside them. The rule shipped: a reviewed list of the 46 wrong
rows (`wrong_short_name`) is refused, curated or not, in any record shape; nothing else changes. Measured: 0
correct ids lost on every set; G6P / F6P / Glu / MAG refused in both shapes; every audit-wrong row refused. The
brief's candidates (a) "owned or held tie overrides curated" and (c) "tie decides" lose correct ids (S1P, PAA, Ara,
D-Glu, 4-HBA, ...) and still write F6P and MAG; (b) keeps all right rows but refuses 12 ambiguous single-shape rows
and still writes F6P, MAG and single-shape G6P. A/B over the corpus and showcases: byte-identical (433 / 433 output
files), so no PathWhiz A/B was needed.

## 1. Audit (step 1)

Scripts in `evidence/VIS-16/scripts/`. Data: VIS-13's saved read-only SELECT of every PathBank compound row
(`C:/t/vis13-work/r1/all_compounds.json`: id, name, short name, synonyms, HMDB / KEGG / ChEBI / PubChem, InChIKey)
and the committed `data/pathbank_short_names.json`. No DB call and no network call in this task. Formulas were not
used: the saved SELECT has none, and a new SELECT was not needed to decide any row (section 6).

- `audit_rows.py` lists every curated row whose short name is not its own name / synonym and that is `owned` or
  `shared`, with the competing rows exactly as `refresh_short_names.build()` finds them: **260 rows** (46 owned, 252
  shared, 38 both). `rows_260.txt` is the readable list.
- The loophole is wider than those 260: `F6P` -> 41456 fructoselysine 6-phosphate and `MAG` -> 40622 mycophenolic
  acid glucuronide are curated but neither owned nor shared (PathBank lists no fructose 6-phosphate row with the
  synonym "F6P"; the second F6P row is the same compound; no other row is called "MAG"). So the curated rows behind
  every probe abbreviation (`probe_rows.py`: VIS-13's list, the reviewer's `abbr.py` list, and the glycolysis / TCA
  set; 19 curated rows) and the non-curated rows the probes showed still written (F6P 42670, G6P 43029, 2PG 6360,
  LAC 18481) were reviewed too. I also skimmed all 724 curated rows with a short name of five characters or fewer that is
  not a truncation of the name (`curated_not_synonym_nontruncation.txt`) and added the clear cases (R5P, Xyl, PQ,
  DR1P, DolPP).
- Verdicts (`make_verdicts.py` -> `audit/verdicts.json`, table `audit/audit_table.tsv` with owners and sharers):
  **right** = the short name names this row's compound; **wrong** = it conventionally names a different compound;
  **amb** = a PathBank label with no conventional meaning (7-letter truncations such as `Aconiti`, initialisms such
  as `4A`, `3D`, `Fema`), or one used for several compounds alike (`CA`, `M1P`, `Ala-Ala`, `dmA`).

| set | rows | right | wrong | amb |
|---|---:|---:|---:|---:|
| 260 curated owned / shared | 260 | 23 | 35 | 202 |
| probe and skim rows outside them | 18 | 6 | 11 | 1 |

Right examples that any "owned / tie overrides curated" rule would refuse: `S1P` 188 (tie with the d16:1 / d19:1
rows), `PAA` 135, `Ara` 505 (L-arabinose; owned by arachidonic acid's "ARA"), `D-Glu` 1849, `4-HBA` 382, `DR5P` 813,
`THFA` 1221, `2HG`, `C3G`, `M3G`, `M6G`, `EDDP`, `FA`. Wrong examples: `G6P` 969 / 43030, `Glu` 395, `G1P` 504 /
2023, `D-Glu` on D-glutamine 40827, `NAG` on sialyl-galactosylceramides, `M6P` on N-acetylmuramate 6-phosphate,
`A5P` on adenosylcobalamin phosphate, `TCA`, `HC`, `EC`, `PA`, `AA`, `Nd`, `Gd`, `Li`.

## 2. Candidates and measurements (step 2)

`evalcand.py` runs the writer's own test for a short-name-only match (imported helper functions) and varies only the
decision; variant **head** is the real committed writer predicate, and it matches (d) on every case. Record shapes:
**single** (the record holds only that row as candidate) and **tie** (it also holds the other rows sharing that
short name, as an ambiguous exact-name match leaves them). "Correct lost" = a right row refused in any shape, or an
amb row refused in the single shape (ACP precedent: a tie of different rows may be refused, a lone match may not).
Full output: `eval/eval_candidates.txt` / `.json`.

| candidate | (i) audit 278 rows x 2 shapes: wrong refused / correct lost | (iii) reviewer tests: wrong refused / lost | (iii) reviewer abbr list: lost | (iv) glycolysis / TCA: wrong refused / still written / lost | (ii) corpus + showcases: refusals vs base |
|---|---|---|---|---|---|
| base (VIS-13) | 2 / 0 | 1 / 0 | 1 (ACP tie) | 348 / 16 / 0 | same 10 |
| (a) owned or held tie overrides curated | 61 / **41** | 5 / 1 (S1P tie) | 2 | 353 / 11 / 0 | same 10 |
| (b) (a) + keep-list of audit-right rows | 61 / **12** (amb, single) | 5 / 0 | 1 | 353 / 11 / 0 | same 10 |
| (c) a held tie overrides curated | 34 / **20** | 4 / 1 | 2 | 352 / 12 / 0 | same 10 |
| **(d) reviewed wrong list, any shape** | **92 / 0** | **11 / 0** | **1 (ACP tie, unchanged)** | **364 / 0 / 0** | **same 10** |
| (b)+(d) | 92 / 12 | 11 / 0 | 1 | 364 / 0 / 0 | same 10 |
| head (committed writer) | 92 / 0 | 11 / 0 | 1 | 364 / 0 / 0 | same 10 |

(i) has 92 wrong cases (46 rows x 2 shapes). (iii) reviewer tests = `test_rev13.py` + `test_rev13b.py`: the one wrong
case still written by every candidate is `MK` -> Melleolide K in the single shape, which VIS-13 pins as kept
(`test_a_shared_short_name_needs_the_tie_in_the_record`); its tie shape is refused as before. (iv) glycolysis / TCA
probe: G6P, F6P, F1,6BP / F16BP / FBP, DHAP, GAP / G3P / GA3P, 1,3-BPG, 3PG, 2PG, PEP, Pyr, Glu, Gln, Asp, OAA, aKG
/ alpha-KG / 2-OG, Suc, Fum, Mal, Cit, Icit, SucCoA, AcCoA, NAD(+), NADH, ATP, ADP, Lac, Glc, Pi, CoA, each against
every PathBank row carrying that short name, both shapes. Rows right there and kept by every candidate: Pyr 164,
Gln 500, AKG 134, GlcA 82, Man 111, Pro 106; G3P 644, DHAP, ATP, ADP and the like are PathBank synonyms and never
short-name-only. 2-OG -> 7134 2-oleoylglycerol is amb (PathBank lists "2-OG" as its synonym; a TCA text means
2-oxoglutarate, a lipid text this row) and stays written by every candidate.

**Chosen: (d).** It is the only candidate with 0 correct lost on every set, and it refuses the most wrong. (a), (b)
and (c) cannot reach F6P, MAG or single-shape G6P at all, because those rows are neither owned nor (in a held tie)
shared. (b)+(d) adds nothing wrong refused over (d) and loses 12 ambiguous single-shape rows.

## 3. Change

- `refresh_short_names.WRONG_SHORT_NAME`: the 46 reviewed rows, id -> "short -> row name: what the short name names
  instead". `refresh()` writes them into the data file as `wrong_short_name` (`build()` and the DB-derived lists are
  unchanged; a refresh keeps the reviewed list).
- `data/pathbank_short_names.json`: the same file plus `wrong_short_name` (46 ids), added by `scripts/add_list.py`
  with no DB call (the other lists byte-identical).
- `writer._short_name_lists()` also requires a non-empty `wrong_short_name` (a list file without it fails closed,
  as every malformed shape did in VIS-13). `writer._short_name_only_pathbank_match()`: after the existing "is it a
  short-name-only match" tests, a row in `wrong_short_name` is refused, before the curated exemption; every other
  decision is VIS-13's. A name or synonym that agrees with the row's full name still keeps the id (the list only
  applies to short-name-only matches).
- New `tests/test_pwml_vis16_curated_short_names.py` (44 tests): G6P (969, 43030, 43029, and "glucose 6-phosphate
  (G6P)"), F6P (41456, 42670), Glu 395 and MAG 40622 refused in the single and tie shapes (MAG has only one PathBank
  row, so its tie shape is the same record); S1P, 4-HBA, Ara, PAA, D-Glu, DR5P, THFA, Gln, Pyr, AKG, Man, GlcA kept
  in both shapes; a full-name match is untouched; data file == constant; a file without the key fails closed;
  `refresh()` writes the list. No existing test edited; no fixture re-recorded.

Boundary: only the three authorised files plus the new test. Nothing under `pipeline/`, `rag/`, `curation/`,
`llm/prompts/`.

## 4. A/B (step 3) and PathWhiz (step 5)

`scripts/ab16.sh` (VIS-13's `ab13.sh`, same replayers, no network, no LLM): base = `git archive 3506f92e`
(`src`, `data`, `reference`), head = `5a8bcb94`, 97 corpus PWMLs + 8 showcases + ent-item6, inside the queued
`vis16-chain` hold. `scripts/bytecmp.py` -> `ab/ab_bytecmp.txt`: **433 files compared (corpus PWMLs and IRs,
showcase pathway.pwml / ours.sbml / pwml_ir.json / final_payload.json / replay.json), 433 identical, 0 differ.**
VIS-13's `abdiff.py` -> `ab/ab16.json`: 106 PWMLs, 106 identical, 0 ids added / removed / changed, element counts
equal. That matches the offline screen ((ii) above: no corpus or showcase record is a short-name-only match to a
listed row). No showcase PWML changed, so no PathWhiz A/B was run (brief step 5).

## 5. Tests and gates

| run | HEAD / tree | result |
|---|---|---|
| `vis16-dev1` (queue; new + VIS-13 tests) | dirty tree before the code commit | **84 passed** (44 new + 40 VIS-13); BW_EXIT=0, FINAL SURVIVING COUNT 0 |
| `vis16-chain` (queue, one hold; `scripts/chain16.sh`) | `5a8bcb94`; A/B and focused ran with only this task's untracked evidence folder present; **suite2's `git status` was empty** (docs moved out before it started) | A/B as section 4 (all 6 replay steps exit 0); focused: pwml **464**, render **54**, final-payload writer **22**, corpus **56**, enrichment + map_ids **123**, equivalence second fixture + canonical **37** passed; suite2: SMOKE **511**; golden seams **2 / 8 / 4 / 24** (unedited); equivalence **8 / 14 / 6**; vision **370 + 1 skipped**; web **85**. Duration 526 s. **BW_EXIT=0, FINAL SURVIVING COUNT 0** |

Logs: `logs/dev1.log`, `logs/chain16.log`. No existing test edited, no fixture re-recorded (none changed).

## 6. Dead ends, not done, slips

- Candidates (a), (b), (c): measured (section 2); not shipped.
- A data-derived signal for F6P / MAG: none found in the saved table. PathBank's fructose 6-phosphate row 40941
  holds "f6p" only inside one comma-separated synonym string (the column is `;`-separated), so `owned` misses it.
  Splitting synonyms on commas would also split every locant name ("1,3-diaminopropane") into junk keys and change
  `owned` for thousands of non-curated rows; not tried.
- N3 (two rows that share no id type count as "the same compound"): not done. A formula fallback needs a new SELECT
  (the saved table has no formula) and would call protonation-state duplicates different (malate C4H4O5 vs malic acid
  C4H6O5), turning duplicate rows into `owned` / `shared` and refusing right ids. Not cheap; open question 3.
- Not reviewed: the ~1,250 curated rows whose short name is six or more characters and not a truncation, and
  non-curated rows whose short name is a PathBank synonym (`AMP` on amprenavir, `CDP` on chlordiazepoxide): open
  question 2.
- Slips (FIRST RULE): twice in this task I started `python -I -` with stdin (once an empty heredoc, once
  `< /dev/null`) while meaning to run a file. Both waited; both were stopped by task id within two minutes, and a
  process check found no python left. No queue or lock involved. The first evaluation run also died on a script bug
  (`first_int` is a closure inside the writer, not a module function) and was re-run.

## 7. Open questions (product owner)

1. **Keep a hand-reviewed list?** The fix is 46 reviewed PathBank ids, not a general rule: only ids someone reviewed
   are refused. Options: (a) keep it (chosen; 0 correct ids lost on every measured set); extend it when a new wrong
   id shows up (one line + the data file). (b) Replace it with "owned or held tie overrides curated" plus a
   keep-list: refuses future wrong rows automatically, but loses 12 ambiguous single-shape ids today and still
   writes F6P / MAG. (c) Both ((b)+(d) in section 2): same loss as (b). Recommendation: (a).
2. **Review the rest?** Not reviewed: ~1,250 curated rows with a longer non-truncation short name, and rows where
   PathBank itself lists a common abbreviation as the synonym of an unrelated compound (`AMP` amprenavir, `CDP`
   chlordiazepoxide, `IMP` imipenem; about 200 cases in the reviewer's abbreviation probe). The second class is
   outside the short-name rule (PathBank says the name is theirs). Options: (a) a second eye-review round (about 2
   hours for the curated rows); (b) a rule preferring a curated row over a non-curated one in a held exact-name tie
   (mapping change, needs a live-run A/B); (c) leave. Recommendation: (a) for curated rows only, when a text needs it.
3. **N3 (rows with no id type in common count as the same compound).** Options: (a) formula fallback (new read-only
   SELECT; risks refusing protonation-state duplicates, needs its own audit); (b) name fallback only (already
   there); (c) leave. Recommendation: (c) until a wrong id from this class shows up in a real run.
4. **ACP tie (VIS-13 open question 8)**: unchanged by this task, still refused in the tie shape.
