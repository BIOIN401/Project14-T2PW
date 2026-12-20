# Job 38: why the slim pipeline is stuck at 187/292 (64%)

Run studied: final36 (commit f220fe54), the 32 run folders in `final36.out`. Read-only job. Nothing under MAIN was changed. Baseline reproduced exactly with the real scorer: **187/292 found, 259 extras, 25 rows passing**.
Tools and raw output are in `C:/t/slimfetch/j38/` (`lib.py`, `base.py`, `poss.tsv`, `misslist.tsv`, `cand.py`, `cand_added.tsv`, `scorer_probe2.py`, `sample_labels.tsv`, `d_all.txt`). Full per-miss table: `job38_misses.csv` (105 rows).
Numbers are marked **M** (measured by replay on saved pathway.json with the real scorer) or **E** (estimate / my hand label).

## 1. Short answer

The 105 misses are not one problem. About half are never fetched, a third are held by a check, and a sixth are the scorer or the gold, not the pipeline.

| Stage | Count | Job 37 (final33) | What it is |
|---|---|---|---|
| A. not fetched | 45 | 46 | no KEGG map named like the row, other map not pulled, PathBank-only step, abstract-only paper, by-name run without paper |
| B. listed, no step made | 8 | 9 | reaction was in the pulled map listing or an agent result, never became a step |
| C. dashed by a check | 35 | 34 | step exists as `possible`; a gate held it |
| D. scorer or gold | 17 | 15 | step is in the run but the scorer cannot see it, or the gold is odd |
| fetched, in the text, LLM did not extract | **0 to 1** | 9 | see Q2: essentially none |
| Total | 105 | 104 | |

(M for the counts; stage assignment by me per miss, see CSV.)

Three things the earlier reports did not say:

1. **The "fetched but not extracted" bucket is empty.** I searched every fetched paper text for co-mentions of each missed step. Only 3 steps are genuinely stated (omega3 24:5->24:6, histamine carnosine, folate DHF->THF). Two are already in the run (scorer name gap, gap-paper step held by a note). The rest were abbreviation lists, reagent lists or different steps.
2. **Gates look right in aggregate but each is wrong about one specific family.** The search loop appends a `common_sense` evidence to every KEGG step it re-proposes, which makes `kegg_promote._plain()` fail, so 26 possible steps can never enter promote or free_steps. Two gold losses come from it directly (caffeine AFMU->AAMU, carotenoid R06950).
3. **The scorer costs about 12 steps and also gives about 3 false "found".** Five narrow scorer fixes recover +11 trusted found and remove 14 extras (M).

Precision of the 259 extras: about **82% real (right plus real-but-not-in-PathBank), 18% wrong** (95% range 12 to 24, E from n=109 labelled). So most "extras" are not errors; 64% recall is the real ceiling problem and the extras are mostly a gold-completeness effect.

## 2. Counts by row

| row | misses | by stage |
|---|---|---|
| b6 | 6 | C 6 |
| caffeine | 3 | C 2, B 1 |
| carnitine | 1 | A 1 |
| carotenoid | 9 | A 1, D 2, C 3, B 3 |
| cysteine | 2 | B 1, A 1 |
| epoxysqualene | 3 | C 2, D 1 |
| farnesene | 2 | A 2 |
| folate | 10 | D 3, C 4, A 3 |
| galactose | 1 | D 1 |
| glutathione | 3 | A 3 |
| heme | 9 | C 7, B 2 |
| histamine | 7 | C 4, D 2, A 1 |
| kdo | 1 | D 1 |
| ketone | 1 | C 1 |
| omega3 | 9 | A 7, D 2 |
| pantothenate | 3 | C 2, D 1 |
| phaseic | 7 | A 5, C 1, B 1 |
| phylloquinol | 3 | D 3 |
| phytanic | 3 | C 1, A 2 |
| plastoquinol | 1 | A 1 |
| pterin | 6 | C 1, A 5 |
| spermidine | 2 | A 1, D 1 |
| sulfate | 7 | A 7 |
| taurine | 2 | A 1, C 1 |
| urea | 4 | A 4 |

Rows with no misses are omitted. The one table of every miss (row, gold step, stage, cause, gate, right or too strict, evidence, fix id) is `job38_misses.csv`.

## 3. Q1: dashed by a check (35 misses)

Measured gate table over all 503 `possible` steps in the 32 runs: kegg_promote `no_gene` 221 (20 match gold forward), `not_chained` 83 (26), loop steps with noEC or quote notes 39, `only_possible` 32, no tool result plus organism no-gene 31 (9), no tool result 23 (16), none 22. 95 possible steps match a gold step forward; 10 match only in reverse.

Replays: flip the chosen `possible` steps to `filled` in the saved pathway.json and rescore with the real `score()` (script `cand.py`). "Wrong" is my label of each newly solid step that matches no gold step (full list in `cand_added.tsv`). Gold recovered is by the scorer, so it can include a coincidental match (see Q3); trusted numbers are in the fix table.

| Cand | Change (check, function) | Steps flipped | Found | Extras | Wrong of the new extras (E) |
|---|---|---|---|---|---|
| K4 | agent says "possible" though the tool returned the id (`llm/agent_ground.py ground`, certainty "possible") | 5 | +4 | +1 | 0 |
| K6 | gap_papers "calls it unclear" note misapplied (`llm/gap_papers.py` ~222) | 1 | +1 | 0 | 0 |
| K7 | kegg_split middle compound unnamed (`lookup/kegg_split.py`, PO ruled strict 2026-12-19) | 2 | +2 | 0 | 0 |
| K2 | EC-less KEGG step touching a solid step (`kegg_promote.free_steps`, A22) | 13 | +5 | +8 | about 4 (bacterial B6 reversal, pantothenol, alt-ABA, formylisoglutamine) |
| K8 | "hsa has no gene so only possible" KEGG module step | 11 | +1 | +7 | 5 (bacterial thiamine module), 2 real |
| K1a | promote bridge between ANY two solid steps (not only stated) | 20 | +4 | +9 | about 3 |
| K1b | promote one-sided: gene-backed, plain, touches a solid step at one end | 46 | +12 | +20 | about 16 (methionine cycle spill into cysteine, folate hub steps, RX glutathione) |
| K1c | K1b plus loop `common_sense` no longer breaking `_plain` | 48 | +10 | +24 | about 19 |
| K5 | agent step held by the organism check (no gene for the EC) | 47 | +5 | +33 | about 20 (caffeine arm duplicates, thiamine bacterial, carotenoid echinenone in a plant) |

Classification of the gates:

- **organism / gene:** right in most cases (bacterial thiamine, echinenone in plants). Too strict when KEGG simply lacks a gene annotation (ABA glucosyltransferase EC 2.4.1.263 in Arabidopsis, phytanoyl-CoA ligase, DHNTP pyrophosphohydrolase, EC 3.6.1.67). I did not confirm these on UniProt (E); that check is still open.
- **KEGG promote `not_chained`:** too strict only when the neighbour is filled or loop-made rather than stated; chain dependencies (heme r46 to r28 and on) fail one after another.
- **KEGG free_steps:** `_plain()` requires every evidence to be a plain KEGG citation, which the loop breaks by adding `common_sense`. The spontaneous rule needs both ends confirmed; R03166 (HMB to uroporphyrinogen I), R04861, R07941 fail on one side.
- **agent_ground:** right to hold agent-only steps, too strict when the agent re-proposes a tool-returned KEGG id (K4).
- **quote:** right in every case I checked.
- **direction (REVERSED R02287, NEVER_SOLID R00220):** right, PO rulings; the three direction-only misses (R02434, folate 42, 53) are really scorer reverse (S3).
- **bugs, not gates:** heme r27 name-join collapse ("Coproporphyrinogen III + O2 -> Coproporphyrinogen III + H2O2", R04178) in `build/name_join`/`kegg.known` (K9); KEGG merges two reactions with the same main pair and loses direction (b6 r12 kinase+phosphatase, K10).

## 4. Q2: fetched but not extracted

Searched each missed step's two compounds as a co-mention in the fetched paper text (`textfind.txt`). Stated in the text: omega3 24:5 n-3 -> 24:6 n-3 (run r5 already extracts it; the miss is the scorer name suffix), histamine carnosine (gap paper states it; step held by the "unclear" note, K6), folate DHF -> THF (reduction, listed once). All other co-mentions are abbreviation tables, reagent lists or different steps (carnitine, histamine methylation of proteins, heme HMB to uroporphyrinogen III not I). So no chunking, truncation, table, legend or prompt loss was found. The real "fetched, not taken" cases are the 8 B misses: reactions listed in a KEGG map (R07973-6 theophylline to 1-MX, carotenoid R07576/7, heme R04973/R04971, cysteine R04861, phaseic R07577) that never became steps because of the MAP_CAP of 25 non-gene reactions (`lookup/kegg.py _frame`) or EC-less listing without a step (E for exact mechanism; the listing hit is M).

## 5. Q3: scorer and gold (17 misses)

Replays with `scorer_probe2.py` on the real run data, baseline 187/259 (M):

| Fix | Where | Change | Found | Extras |
|---|---|---|---|---|
| S1 names | `score.py` `norm()` line 68, `run_steps` keys | strip trailing "(...)" and anomer/isomer suffix only when the exact key misses (carotenoid gold10 isomer, omega3 24:6, galactose Glc1P->Glc6P, spermidine dcAdoMet, ETA ChEBI gap, phytanic) | +3 | -3 |
| S2 GDP/GTP currency | `CURRENCY` line 21, `CURRENCY_IDS` line 39 | add GDP, GTP (pantothenate gold7) | +1 | -1 |
| S3 reverse | `score()` line 124 | accept reverse only with mirrored currency and same main count (ABA-GE, urocanase, DHFR) | +3 | -3 |
| S4 private chain | `score()` | run step = two gold steps with a private intermediate (epoxysqualene FPP->presqualene->squalene) | +1 | -2 |
| S5 lumped run step | `score()` | run step lumps 2 to 3 gold steps through private intermediates, non-hub ends (phylloquinol +3) | +3 | -5 |
| all five | | | **187 to 199 (+12; +11 trusted, one spurious kdo)** | **259 to 245 (-14)** |

A naive reverse accept gave +9 with 4 false positives (histamine carnosine, folate gold2, b6 gold6, pantothenate gold8), so the mirrored-currency rule is required. Folate methenyl pairs (gold7/13) are true formal reverses the mirror rule misses (+2 more by hand).

Scorer leniency also gives false "found": caffeine r32 theophylline -> 3-methylxanthine matched through formaldehyde, plastoquinol r7 through IPP. Any scorer change should tighten as well (require one non-currency key on both sides that is not a shared co-product); not measured.

Gold problems: folate gold21/40 written backwards; histamine/folate gold duplicates of the same His-tRNA step; carotenoid NCED+ABA2 lumped; kdo a spurious odd step.

## 6. Q4: not fetched (45 misses)

Per row, the retrieval step that would change it (mapped in the CSV, fix ids R1/R2):

| Cause | Misses (rows) | Retrieval change | Risk |
|---|---|---|---|
| no KEGG map named like the row | spermidine, omega3, phaseic, pterin, sulfate, farnesene, epoxysqualene, plastoquinol (about 17) | name the map from the row's compounds when the title match fails (R1) | map hub spill |
| other map not pulled | urea transaminases (4), tRNA charging R03655/R03650 (map00970), folate polyglutamation R04241/2 (map00790), glutathione R07113, sulfur map00920, fatty acids map01040 (about 14) | follow the run's own compounds into the second map when they sit on a stated step | spill; needs the link rule |
| PathBank-only | methyl-GSH, 2-hydroxyphytanoyl lyase, PAPS sulfotransferases (about 6) | none from KEGG; PathBank-only | none |
| abstract-only paper / by-name run without paper | phaseic (1,050 chars), sulfate, phytanic, farnesene, epoxysqualene, phylloquinol, taurine, pantothenate (about 8) | paper fetch (named must-fix in ERRORS) | none |

Model recalls of map ids are unreliable (urea asked hsa00190 repeatedly; from job 37, not re-measured).

## 7. Q5: the 259 extras

Stratified sample of 109 across 28 rows (101 sampled plus census of the 23 KEGG link/connect steps and 3 split steps, plus 8 extra). Labels: R duplicate or alternate of a found gold step (scorer gap), N real but not in PathBank, W wrong (E, my labels, not independently reviewed).

| Source | Population | n | R | N | W | Wrong rate |
|---|---|---|---|---|---|---|
| paper quote (incl. paper+KEGG) | 145 | 42 | 11 | 24 | 7 | 17% |
| agent loop | 47 | 20 | 5 | 14 | 1 | 5% |
| KEGG backbone | 34 | 14 | 6 | 6 | 2 | 14% |
| KEGG link / connect | 23 | 23 (census) | 0 | 8 | 15 | **65%** |
| KEGG split | 3 | 3 (census) | 0 | 3 | 0 | 0% |
| other DB backbone | 7 | 7 (census) | 4 | 3 | 0 | 0% |

Population estimate: R about 68, N about 144, W about 46 of 259, so **wrong 17.9% (stratified se 3.0, 95% range 12.0 to 23.8)**, real 82%, duplicates of gold (scorer name gap) 26%. Wrong subcodes: off-pathway 10, other organism 4, direction 2, vague 2, dubious 2, mechanism 1, artefact 1, in vitro 1, mislabel 1, mismatch 1. Worst offenders: KEGG link/connect hub spill (SHMT, ALT, GDH, GCL, sarcosine, betaine aldehyde), galactose in-vitro uronic-acid steps, thiamine bacterial module, taurocyamine.

## 8. Ranked fix list

Ranked by found gained per wrong extra added. Wrong counts are E. "PO" marks a decision.

| Rank | Fix | Where | Found | Extras | Wrong | Rows | Risk | PO? |
|---|---|---|---|---|---|---|---|---|
| 1 | S1-S5 scorer fixes (five) | `tests/set/score.py` lines 21, 39, 68, 124 | +11 trusted | -14 | 0 | 10 | low (measure only; false-found check) | no |
| 2 | K4 tool-grounded agent step no longer held for "possible" | `llm/agent_ground.py` | +4 | +1 | 0 | 4 | low | no |
| 3 | K6 "calls it unclear" misapplied | `llm/gap_papers.py` ~222 | +1 | 0 | 0 | 1 | low | no |
| 4 | K7 kegg_split middle compound unnamed | `lookup/kegg_split.py` | +2 | 0 | 0 | 1 (b6) | contradicts PO ruling 2026-12-19 | **yes** |
| 5 | K9 name-join collapse (heme r27), K10 KEGG merge keeps direction (b6 r12) | `build/name_join`, `lookup/kegg.py` | +2 (E) | about 0 | 0 | 2 | medium; not replayed | no |
| 6 | K2 EC-less steps touching the chain | `lookup/kegg_promote.py free_steps` | +5 | +8 | about 4 | 7 | medium | yes (A22 line) |
| 7 | K3 listed-but-no-step (MAP_CAP, EC-less) | `lookup/kegg.py _frame` | up to +8 (E) | not replayed | not measured | 4 | map spill | yes |
| 8 | R1/R2 retrieval of other maps and by-title map | `lookup/kegg.py` | up to +20 (E) | not measured | not measured | many | hub spill like K1b | yes |
| 9 | K1a promote bridge between any two solid steps | `kegg_promote.promote` | +4 | +9 | about 3 | 8 | medium | yes |
| flagged | K1b/K1c one-sided promote | `kegg_promote.promote` | +12/+10 | +20/+24 | about 16/19 | 11 | **adds more wrong than found** | no, reject |
| flagged | K5 organism-gene override | `llm/agent_ground.py` | +5 | +33 | about 20 | 17 | **adds more wrong than found** | no, reject |
| flagged | K8 module "no gene" step solid | `kegg.py` | +1 | +7 | 5 | 6 | **adds more wrong than found** | no, reject |

Note on K5: caffeine arm duplicates are real but redundant; the wrong ones are bacterial thiamine and plant echinenone. The UniProt check of the organism claims is still open; it could rescue a few real ones (phytanoyl-CoA ligase, AtNUDX1, UGT71B6) with a specific allow-list, not the whole check.

## 9. Top job proposals

1. **Scorer repair (S1-S5).** Scope: `slim/tests/set/score.py` only, plus a gold fix list (folate 21/40 direction, kdo odd step). Test: rerun baseline to 187/259 unchanged, then new run gives 199/245; list every newly found step and confirm no coincidental co-product match. Expected: found +11 trusted, extras -14, zero risk to the pipeline. Do this first because it makes every other number honest.
2. **Search-loop evidence fix plus agent_ground tool-grounded steps (K4, `_plain`).** Scope: `llm/agent_ground.py`, `lookup/kegg_promote.py _plain`. Stop attaching `common_sense` to steps whose KEGG evidence is tool-returned. Test: replay on the 26 KEGG:map plus common_sense steps; most are bacterial so keep the organism check. Expected +4 found, +1 extra, caffeine r19 and carotenoid r55 recoverable.
3. **gap_papers note + name_join + merge direction (K6, K9, K10).** Scope: `llm/gap_papers.py`, `build/name_join`, `lookup/kegg.py`. Test: histamine r16 solid; heme r27 products distinct; b6 r12 keeps both reactions. Expected +3 found, 0 extras.
4. **Second-map and by-name-map retrieval (R1/R2).** Scope: `lookup/kegg.py`, `lookup/kegg_map.py`. Pull map00970, map00790, map00920 and a name search when title match fails; grow only through a stated step. Test: replay needs live KEGG GETs; check the 14 other-map misses. Needs a PO decision on hub spill; the K1b result shows the cost is high without a hub guard.
5. **Open one question to the PO:** K7 (b6 split) and the A22 line on EC-less steps (K2). Both trade a few found for known wrong steps.

## 10. What is not done

- UniProt/KEGG GETs to verify organism-gene claims (EC 6.2.1.24 human, EC 3.6.1.67 Arabidopsis, EC 2.4.1.263 Arabidopsis, CYP1A2 N3-demethylation): not run. Treat organism-gate verdicts as E.
- Per-step labels for the K1b/K5 added steps are my judgment, not an independent reviewer's.
- K9/K10/K3/R1 not replayed; numbers are estimates.
