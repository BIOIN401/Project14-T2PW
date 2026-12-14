# CHECK9 root-cause report (read-only diagnosis, 2026-12-13)

Code: C:/t/oq/F4 at 62d4cce6. Runs: C:/t/vis-runs/test-build/data/work/item-51..59/attempt-1/out. Server log: test-build/data/logs/uvicorn-20261213-131233.log.
Scratch scripts: C:/t/vis-runs/scratch/diag/*.py. One offline replay (replay.py) read the F4 Rhea cache C:/t/oq/F4/clean_model_cache with no fetcher (no network, no writes).
Slip: one `python -` with `</dev/null` hung; stopped with TaskStop, no side effects.
Judgement calls (step matching, lump-aware counts) are mine. Where I did not trace to code it says UNVERIFIED.

Important caveat for every count below: for the two refused runs (52, 54) `final_mapped.json` is the PRE-enrichment payload (no Rhea anchoring, no F19, no consolidation). See Q5.

---------------------------------------------------------------------------------------------------
## Q1. Carotenoid (53): why only 3 reactions

Counts at each stage (item-53):
| stage | reactions | evidence |
|---|---|---|
| Stage-1 extraction, draws 1-3 (main chunk) | 2 each: IPP+DMAPP->GGPP, GGPP->phytoene | llm_raw_responses.jsonl rows 1-3; draws 4-6 (second chunk) 0 reactions |
| stage1_payload.json | 2 | |
| Stage-2 inference | +1: "phytoene -> lycopene + a-carotene + b-carotene" with 5 enzymes (PDS, ZDS, Z-ISO, CRTISO, LCYB), provenance "inferred" | raw rows 25 and 28 |
| merged_payload.json | 3 | |
| RAG round 0 | 2 candidates accepted (beta-carotene -> beta-CC, GGPP -> phytoene), 1176 rejected, then the whole delta REFUSED by the graph-delta validator (mutated_element, provenance), previous graph kept | child.log line 1; rag_admission_report.json counts |
| final payload stages (anchoring, F19, consolidation) | 3 -> 3 | final_payload_fill_report.json output_stages.reaction_anchoring.expansion |
| quarantine / export | 3 reactions; 8 of 13 interactions dropped (PIF1 etc.), LCYB dropped from the lumped step | quarantine_report.json, removed_entity_report.json |

Root cause: the paper (a review, PMID 33530294) states the whole chain in ONE sentence ("several desaturations (ZDS, PDS), isomerizations (Z-ISO, CRTISO) and cyclations (LCYB, LCYE) to produce ... lycopene and a- and b-carotene"; merged_payload source text @8924). Stage 1 never splits it; Stage 2 turns it into one lumped step. The step is lost, not to a filter, but because nothing expands it:
- F19 refused it with `needs_one_main_substrate_and_product` (final_payload_expand.py:111-113): outputs are three mains (lycopene, a-carotene, b-carotene).
- Replay of that step (replay.py): Rhea cache has 7 records for the 4 identified enzymes forming a phytoene -> ... -> lycopene chain (RHEA:30175/46152/46156/30967/30955/30971), so with ONE output the chain would exist. A second obstacle would remain: LCYB (cyclase) is in the enzyme list but owns no record on a phytoene->lycopene chain, so `enzyme_without_step` (final_payload_expand.py:129-130) would refuse. The earlier offline 4->8 run must have had a single-output lump without a cyclase. UNVERIFIED (I did not see that run).
- RAG's two accepted steps were lost to the delta refusal (child.log line 1). Cause of the refusal (mutated_element/provenance) not traced. UNVERIFIED.
- Also: GGPP synthesis ended with no enzyme (GGPPS had no UniProt id; the id fill only produced a suggestion, fill report `suggestions`).

---------------------------------------------------------------------------------------------------
## Q2. F19 step filling: why no expansion on JA (51) and carotenoid (53)

Path: anchor_reactions (final_payload_reactions.py:1104) -> at its end `XP.expand_reactions` (final_payload_reactions.py:1154) -> `_expand_one` (final_payload_expand.py:100-162). Every step with >=2 enzyme NAMES is treated as a lump (line 105-106).

Carotenoid: see Q1 (line 111-113, `needs_one_main_substrate_and_product`).

JA (51), report `expansion.refused = {no_chain: 2, needs_one_main_substrate_and_product: 1}`:
- "OPDA synthesis" (alpha-linolenic acid -> OPDA; AOC, AtLOX4, AtLOX6, all with UniProt/EC): replay found 3 records (LOX x2: RHEA:22780, 34495; AOC: RHEA:22592). The chain linolenate -> 13-HPOTE -> allene oxide -> OPDA needs allene oxide synthase (CYP74A) and no enzyme of the step is AOS, so `_records` (queries only the NAMED enzymes' accessions/ECs, final_payload_expand.py:35-44) never fetches that hop. `_paths` returns [] -> `no_chain` at final_payload_expand.py:119-120. Cause is by design (the paper omitted a catalyst), not a bug.
- "OPDA to dinor-OPDA conversion" (ACX, enoyl-CoA hydratase): 19 records, all generic acyl-CoA classes ("a 2,3-saturated acyl-CoA"); the step's endpoints are free acids (OPDA, dnOPDA), so no node ever equals A or B -> `no_chain` (same line).
- Second "OPDA synthesis" row (name mangled "cis-(", F14): two main outputs -> `needs_one_main...` (line 111-113).
- Steps with 0-1 enzyme (dinor-OPDA->4,5-ddh-JA, JA decarboxylation) are never candidates (line 105-106).
Other runs for completeness: caffeine 4x `no_chain` plus 1x needs_one_main (isozyme lists read as lumps), glutathione 2x `no_chain`, spermidine `enzyme_without_identifier` (the proenzyme complex has no id), flavonoid expanded (see Q5).

---------------------------------------------------------------------------------------------------
## Q3. Spermidine/spermine (56): are the ~26 "added from Rhea" marks right

They are NOT added steps. `expansion` added 0 steps (refused enzyme_without_identifier). The 26 hover marks (check9/6-...html) come from 12 added PARTICIPANTS (fill report `participants_added: 12`, `compounds_added: 7`) on 5 anchored steps (completion.participants[*].added):
- Putrescine synthesis (RHEA:22964): +H+ (input), +CO2 (output). Correct; PathBank has the same equation.
- Spermidine synthesis (RHEA:12721), Spermine synthesis (RHEA:19973): +H+ output. Correct.
- N1-acetylspermine oxidation (RHEA:25800) and Spermine oxidation (RHEA:25804): +O2, +H2O, +3-acetamidopropanal / 3-aminopropanal, +H2O2. Correct per the Rhea records (APAO / SMO chemistry).
Each participant shows up in several drawn elements (node, edge, label), hence 26 marks. Verdict: correct for the pathway, not over-filling. The organism (Homo sapiens) is consistent with the UniProt ids used (P11926, P19623, P52788, Q9NWM0, Q6QHF9).

But 56 has REAL errors that the marks do not reveal:
1. Wrong substrate, lost step. Stage 2 emitted an interaction `spermidine SAME_AS N1-acetylspermidine` (confidence 0.7, inferred; llm_raw_responses.jsonl row 28; merged_payload.json line 1448). process_normalizer.py:2545-2565 builds union-find classes from every SAME_AS interaction and rewrites names (:2768+). N1-acetylspermidine was folded into spermidine, so "N1-acetylspermidine oxidation" became spermidine -> putrescine (wrong), and "Polyamine acetylation" (spermidine -> N1-acetylspermidine) became spermidine -> spermidine and was quarantined as `coarse_grained_same_entity_transformation` (process_normalizer.py:4283-4285). This is a biology error; scan of all 9 merged payloads found no other wrong SAME_AS (others are abbreviations: JA/JA-Ile/OPDA/BH4/PEP/DAHP...).
2. Catalysts of the three core steps dropped (ODC, spermidine synthase, spermine synthase): see Q7 item A. The drawing therefore shows "putrescine + dcAdoMet -> spermidine" with the WRONG enzyme left (S-adenosylmethionine decarboxylase) (compare-6).
3. Bad extracted steps: "AdoMetDC inactivation: pyruvoyl -> L-alanine" (not a pathway step) and "MTA degradation -> pyruvate" (MTAP gives adenine + MTR-1-P; lumped/wrong); "Spermine oxidation" appears twice (one anchored, one not).
4. Two transports withheld (Putrescine efflux, Arginine uptake) as `transport_withheld_from_pwml` (Q7 item C).
PathBank PW000037 has 5 steps (SAM synthase, ODC, SAMDC, SpdS, SpmS): 4 matched, the SAM synthetase step missing; the catabolic back-conversion steps are paper-stated and biologically valid (SMO, APAO), not in PathBank.

---------------------------------------------------------------------------------------------------
## Q4. GID1 in gibberellin (52)

Not the regulators-as-enzymes bug. GID1 is never an enzyme/catalyst:
- stage1_payload.json: protein row "GID1" (line 716), complex "GA-GID1 complex" (880), interactions "GA binds GID1" (1567-1570, evidence "binding of GA to its receptor GID1") and "GA-GID1 complex binds DELLA" (1585-1589).
- No reaction lists it (final_mapped reactions 0-8 enzymes: CPS, KS, KO, KAO, GA20ox x2, GA3ox x2, CYP72A9).
- Fallback SBML (check9/2-gibberellin...sbml.xml): GID1 is species s_23, used only as a binding interaction (i_12, kind="binding", SBO:0000177) and a complex member (line 1105). Its name provenance is "inferred" (Stage 2 added it).
- The SBML modifiers are 12: 7 catalysts (SBO:0000013) plus regulators typed correctly as inhibitor (SBO:0000020: Mg2+, GGPP, PIL5, SOMNUS) / stimulator (SBO:0000459: GAI). Those are real paper claims ("SOMNUS inhibits AtGA3ox1"; "suppressed synergistically by Mg2+ and GGPP"), correctly typed.
Why GID1 refused the run: quarantine_report.json strict_invariants.unexportable_entities = [{proteins, GID1, protein_missing_external_identity}] -> refusal reason `unexportable_entity:1` (strict_quarantine.py:4340, 4417-4418; test at :762-777). It also quarantined 7 interactions that touch id-less proteins (TPR/GAF1, PIL5->GA2ox2, GA binds GID1, SCL3->IDDs, SOMNUS->GA2ox2, GAF1->GA20ox2).

New real bug found in the GA output: GA 1, GA 4 and generic "GA" all carry mapped_ids.kegg = C11484 (final_mapped.json compounds). The SBML export merges rows with the same database id (SBML omission note: "row carries a database id an earlier row of the same kind carries; the rows are one entity and the first is kept", omissions "GA 4", "GA"), so "GA 9 -> GA 4" is drawn and written as "GA 9 -> GA 1" (check9 compare-2 shows only GA 1). Where the shared id is assigned is UNVERIFIED (mapping stage; not traced).

---------------------------------------------------------------------------------------------------
## Q5. Which drawings came from the watcher's fallback

Fallback = new5.py `fallback()` (test-build/new5.py:15-21; used by known5.py -> runjobs.sh): called only when the server download of svg or sbml fails (new5.py:41-47); it runs `t2pw.vision.serve` from C:/t/oq/F4/src with only T2PW_OFFLINE_CURATOR=1 and T2PW_RHEA_ANCHORING=1 set (so no consolidation / possible-steps / F19 flags).
Evidence, by job:
- 52 gibberellin: uvicorn 404 on svg, html, sbml; check9.log note "drawn directly from the run, the page link refused it"; check9/2-...svg is byte-identical to test-build/fallback/51-gibberellin-biosynthesis/default.svg. FALLBACK.
- 54 flavonoid: same (404s, note, byte-identical to fallback/53-flavonoid-biosynthesis/default.svg). FALLBACK.
- 51 JA: result status "fail" (pwml_export, "PWML IR validation failed"), but all three downloads returned 200 and the note is empty: SERVER drawing (the web route accepts a PWML-only failure, vision/refusal.py:30-33, web_routes.py:84).
- 53, 55, 56, 57, 58, 59: 200 on all three downloads, empty notes: SERVER.
(The numbering in check9 is item-1 stem offset: stem 2 = item 52, stem 4 = item 54.)

Why the server refused 52 and 54: web_routes.run_dir_of (vision/web_routes.py:84) serves only release_ready / review_required runs or `pwml_only_result`. Both runs failed at stage post_pipeline with `final_gate_report_missing`; the report is only written when quarantine_ok (postpipeline.py:430-433, gate_reports.py:372-377 `REASON_FINAL_REPORT_MISSING`), so the real reason is hidden and vision/refusal.py:49-56 (`_PWML_GATE` regex) cannot recognise it ("a missing gate report" is deliberately treated as a judgement on the pathway itself, refusal.py comment).
- 52: quarantine refusal `unexportable_entity:1` (GID1, missing identity). PWML-only in nature.
- 54: quarantine refusal `unaccounted_locked_reactions:1` = F19 bug: final_payload_expand.py:159-160 appends the quarantine record without a top-level `locked_reaction_id` (grep: the key does not occur in the file), while strict_quarantine._lock_id (:2787) reads only the top level, so the expanded lumped step "C4H and 4CL reaction" (rxn_lock_001) counts as lost (quarantine_report locked_reactions: found 5, exported 4, unaccounted 1). A real accounting guard, correctly failing on a bad record. 1-line fix.
Consequence for the fallback drawings: on quarantine refusal the enriched payload is discarded and `final_mapped.json` is the pre-enrichment payload (postpipeline.py:1521-1535 comment; evidence: 52 and 54 final_mapped.json reactions have no `completion`, no `expanded_from`, no consolidation although the fill report says 3 anchored in 52 and 3 anchored + 3 expanded + 1 merged in 54). So the flavonoid drawing in check9 does NOT show F19's 3 added steps, and the fallback env also lacks the other flags. check9 results for 52/54 are not representative of the real output.

---------------------------------------------------------------------------------------------------
## Q6. Step-by-step match against PathBank (counted by me, synonyms accepted)

Rule: a lumped step of ours counts as matched for each PathBank step it spans (both ends inside the span). "extra" = distinct steps not in PathBank; dup = duplicate rows. Numbers come from the SBML step lists in check9/compare-*.txt plus final_mapped.json.
| # | pathway (PW) | PB steps | ours (rows) | matched | missing | extra (distinct) | notes |
|---|---|---|---|---|---|---|---|
| 51 | JA (PW122500) | 19 | 13 | 4 | 15 | 6 | matched = LOX/AOS/AOC (one lumped LA->OPDA row) + OPR reduction. Lumped OPDA->dnOPDA (ACX; MFP) touches 1 of the 12 beta-oxidation steps only partially (not counted). Extras: JA->JA-Ile, JA->cis-jasmone, JA->12-OH-JA, JA-Ile->12-OH-JA, 4,5-ddhJA->JA, dnOPDA->4,5-ddhJA. 4 dup rows (LA->OPDA x2, OPDA->JA x3, ddhJA->JA x2). Mangled "cis-(" output (F14) |
| 52 | GA (PW123683) | 30 | 9 (+2 transports) | 17 (16 in the SBML) | 13 | 0 (+2 transports not in PB) | lumps: KO spans 3, KAO 3, GA20ox 3+3. Missing: 2 aldehyde GA12->GA53 variants, GA15->GA44, GA9->GA20, 8 GA 2-oxidation catabolic steps. SBML turns GA9->GA4 into GA9->GA1 (shared KEGG id, Q4). Fallback (pre-enrichment) |
| 53 | carotenoid (PW123846) | 41 | 3 (+1 transport) | 13 | 28 | 1 | lumps: GGPP->phytoene spans 2, phytoene->lycopene 7, ->a/b-carotene 4. Missing xanthophyll cycle, ABA branch, carlactone etc. Extra: IPP+DMAPP->GGPP. Strict 1:1 matches: 0 |
| 54 | flavonoid (PW012881) | 42 | 15 rows (9 distinct) | 7 | 35 | 5 | matched CHI 1, CHS 1, F3H 1, DFR 2, ANS 2; no PB step for PAL, 4CL, FLS, glycosylation (extras) and PB has C4H only on the CoA ester. 6 dup rows (PAL, 4CL, CHS, CHI, F3H, DFR each stated twice, once by the Stage-1 name and once by the Stage-2 name). F19's 3 expansions are NOT in this output (Q5) |
| 55 | caffeine (PW000015) | 12 | 6 | 6 | 6 | 0 | caffeine -> paraxanthine / theobromine / theophylline / trimethyluric, paraxanthine -> 1,7-DMU matched; AFMU matched only inside a bad lumped row "paraxanthine -> 1-methylxanthine + 1-methyluric acid + AFMU + 1,7-DMU". Missing: paraxanthine->7-MX, theophylline->1-MX, 1-MX->1-MU, 7-MX->7-MU, theobromine->3,7-DMU, AFMU->AAMU |
| 56 | spermidine/spermine (PW000037) | 5 | 10 | 4 | 1 | 5 distinct + 1 dup | missing SAM synthetase. Extras: SMO (x2), APAO x2 (one with wrong substrate), MTA->pyruvate, pyruvoyl->Ala. Enzymes wrong/missing on 3 steps |
| 57 | glutathione (PW000004) | 12 | 7 (12 before duplicate merge) | 2 | 10 | 5 | matched GCL, GS. Extras: Met->SAM, Hcy+Ser->cystathionine, cystathionine->Cys, SAH->Hcy+Ado, Hcy->Met (transsulfuration/methionine cycle; valid biology, outside PW000004). Missing the gamma-glutamyl cycle and GST/GPx/GR steps |
| 58 | BH4 (PW000140) | 17 | 8 | 9 | 8 | 4 | lumps: GTP->DHNTP spans 4, SR step spans 3. Different branch: ours sepiapterin->7,8-BH2 (SR) vs PB sepiapterin->7,8-dihydroneopterin. Extras: sepiapterin->BH2, PCD (BH4-4a-carbinolamine -> q-BH2), q-BH2->BH4 (DHPR), BH4->carbinolamine (valid recycling) |
| 59 | shikimate (PW012867) | 7 | 10 | 7 | 0 | 3 | all 7 steps matched, but 5 of the 7 lost their enzyme (Q7 A: DAHP synthase, DHQ synthase, shikimate kinase, EPSP synthase, chorismate synthase). Extras: anthranilate synthase branch (2 + 1 alternative ammonia form) |
Totals: matched 69, missing 116 (of 185 PB steps), counting lumps; strict one-to-one matches are far fewer for 51, 53, 54, 58.

---------------------------------------------------------------------------------------------------
## Q7. Strict quarantine checks that exist for PWML, which runs they hit, smallest change

Entry points: strict_quarantine.py (quarantine_and_close :4019), run via postpipeline.freeze_canonical_payload (:380-486); gate verdict gate_reports.py:343-410; web gate vision/refusal.py + vision/web_routes.py:84. Web jobs run strict (result `mode: "strict"`); `strict_db` comes from `state.get("pwml_strict_db", True)` (service/export.py:127, extraction.py:1030, post_run.py:206) and nothing in the web path sets it, so it is always True.

### PWML-only checks (the PathWhiz importer needs them; SBML and the drawing do not)
| id | check | code | effect | hit by |
|---|---|---|---|---|
| A | `ambiguous_entity_type:protein_complexes+proteins` : a protein row and a protein_complex row with the same normalised name (a PWML enzyme wrapper named like the protein, e.g. complex "Ornithine decarboxylase" vs protein "ornithine decarboxylase") | _build_registry :674-700, registry.ambiguous, _failing_actors :1437-1445, _essential_participant_verdict :1366-1375 | the ENZYME is dropped from the kept reaction (`reaction_actor_dropped_reaction_kept`), then both rows go `degree_zero_after_quarantine`; or the whole interaction is dropped | 53 (LCYB), 54 (11 enzyme slots: PAL, CHS, CHI, F3H, FLS, C4H, DFR), 56 (ODC, SpdS, SpmS + 5 interactions), 57 (CBS x2, MetSyn), 58 (SR x2, DHFR, DHPR), 59 (5 enzymes). 6 of 9 runs. Wrapper name origin (PathBank complex match in map_ids._rewrite_reaction_protein_enzymes_to_complexes, :8756) UNVERIFIED |
| B | `protein_missing_external_identity`, `protein_missing_species`, `protein_complex_missing_species`, `protein_complex_missing_components` (generated wrapper) | _entity_representability :719-812 (identity :762-777); `_unexportable_entities` :2757 gives the whole-run refusal `unexportable_entity:N` (:4417-4418) | whole run refused (52) or process quarantined (interactions) | 52 refused (GID1; plus 7 interactions), 53 (6 interactions + 2 complex-missing-components dropped, run passes with review reason `omitted_from_pwml:8_processes+3_actors`), 57 (protein_missing_exte... removed row) |
| C | transport / transporter "withheld from PWML" (IR warning codes) | strict_quarantine.py:3426 IR_WITHHELD_TRANSPORT_CODES, _downstream_gate_errors :3483-3530 (validate_pre_export + build_pwml_ir) | transports vanish from drawing and SBML | 56 (Putrescine efflux, Arginine uptake) |
| D | wrapper creation / placeholder enzymes (Unknown-backed complexes) | _wrap_bare_reaction_enzymes :3072, _placeholder_unidentified_enzymes :3285 (strict_db only) | adds synthetic complexes that feed A | all runs with enzymes |
| E | PWML IR validation (`unresolved_biological_state`, ambiguous rows) | pwml/ir via postpipeline.py:2142-2152, writer.py:3576 | job status "fail" at pwml_export although drawing/SBML exist; web already treats it as PWML-only (refusal.py:30) | 51 (location rows for "endoplasmic reticulum state" added by Stage 2 response row 26 with `biological_states: []`; no state row exists) |
| F | `final_gate_report_missing` (consequence of any quarantine refusal) | gate_reports.py:372-377; postpipeline.py:430-433 | hides the real reason, blocks the web route | 52, 54 |

### Checks that protect biology / SBML correctness and must stay refusals
- `unaccounted_locked_reactions` (strict_quarantine.py:2787-2890, :4338): guarantees no extracted step is silently lost. It correctly caught the F19 bug (54).
- `entity_type_overlaps` (:2730) and the name-kind rules (`_keep_one_kind_per_name` :1942): a name that is compound and protein/nucleic acid.
- `degree_zero_exports` (:2891), `closure_converged`, `missing_<slot>` / `malformed_participant` / `undeclared_entity_in_*` (_essential_participant_verdict :1371-1388), `unresolved_actor_in_*`, `non_protein_actor_in_*` (:1450-1452): broken references would make an invalid SBML or an untrue drawing.
- weak-evidence / out-of-scope / `_unsupported_reactions` support gate (:1479, :3616) and the empty-graph coverage refusal.
- Reaction anchoring/consolidation guards are in the final payload stages, not here.

### Smallest changes (not done; for the PO to choose)
1. Let a missing UniProt/DrugBank/species id not refuse (web path only): set `state["pwml_strict_db"] = False` where the web request builds its state (service/pathway.py near line 249, where `state[ex.DEADLINE_STATE_KEY]` is set). 1 line, 1 file. Effect: `_entity_representability` returns True for proteins (:762-763) and `_placeholder_unidentified_enzymes` is skipped (:4085-4087); quarantine no longer drops id-less interactions (B). The "no database id" note then needs one line in the drawing/SBML (output view already "keeps such a protein and marks it", refusal.py comment). UNVERIFIED: whether every downstream gate (`validate_pre_export`, build_pwml_ir, required-field gate) honours strict_db=False in all the codes seen (`gate.protein_*_is_missing_a_uniprot`); it was designed to (strict_quarantine.py:4056-4058). A test run is needed.
2. Alternative that touches only the web gate: in vision/web_routes.run_dir_of (:79-91) also serve a post_pipeline failure whose `out/quarantine_report.json` has only identity reasons (every `strict_invariants.unexportable_entities[*].reason` in {protein_missing_external_identity, protein_missing_species, protein_complex_missing_species}; no overlaps / degree-zero / unaccounted locks; converged). About 15 lines, 1 file + test. It does not fix the pre-enrichment payload problem (Q5), so the drawing of such runs stays poor.
3. Make the refusal reason visible: gate_reports.py:372-377 / postpipeline.py:433 write the quarantine refusal_reasons into the failure message (about 3 lines).
4. Fix A (the largest data loss, 6 of 9 runs): treat a generated single-protein wrapper complex with the same normalised name as its only component as the same entity in `_build_registry` (:674-700) (the SBML exporter already does this: "row is a complex that only wraps this protein"), or name the wrapper `<name> complex`. About 10-20 lines in strict_quarantine.py plus a test; needs a reviewer because it changes what the strict gate keeps.

---------------------------------------------------------------------------------------------------
## Ranked fix list (value per effort)

1. F19 quarantine record: add `"locked_reaction_id": rx.get("locked_reaction_id")` at final_payload_expand.py:159-160 (1 line, 1 file). Unblocks flavonoid and every future F19 expansion of a locked step.
2. Enzyme loss to the wrapper-name clash (Q7 A; strict_quarantine.py:674-700, 1366-1445): 10-20 lines. Restores catalysts in 6 of 9 runs (shikimate 5 of 7 steps, BH4, glutathione, spermidine/spermine, flavonoid). Highest biological value.
3. Missing-id refusals (Q7 B and Q5): `pwml_strict_db = False` in the web state (1 line) or the web-gate change (about 15 lines); plus the 3-line message fix. Stops GA-type refusals and the silent loss of 8/7 interactions (53, 52) and 2 transports (56).
4. Write the enriched payload to final_mapped.json even when quarantine refuses, or have the web route draw from it (postpipeline.py:1521-1535 area, 5-10 lines, needs a reviewer): otherwise refused runs lose anchoring, F19 and consolidation.
5. SAME_AS rewrite (process_normalizer.py:2545-2565): require the two names to be name variants/abbreviations (or share a ChEBI id) before union; about 10 lines + test. Stops the N1-acetylspermidine collapse (wrong substrate, lost step).
6. GA 1 / GA 4 / GA sharing KEGG C11484: find the id-assignment step (mapping, UNVERIFIED) and refuse an id shared by differently named compounds, or stop the SBML exporter merging by a cross-reference-only id; 5-15 lines. Currently turns GA9->GA4 into GA9->GA1.
7. F19 for multi-output / unmatched-enzyme lumps (final_payload_expand.py:111-113, 129-130): try each main output as the end point, ignore enzymes with no record on the chain with a note; about 20 lines, needs its own review. Would expand the carotenoid step (4+ steps).
8. Stage 2 location rows that name an undeclared state (JA "endoplasmic reticulum state"): create the state or drop the row at merge; about 10 lines. Cosmetic for the drawing (job shows "fail").
9. RAG round-0 delta refusal (mutated_element, provenance; child.log line 1, carotenoid): cause not traced; investigate before relying on RAG for step recovery.
10. Unfixed bugs still visible: F14 name mangling ("cis-("), duplicate steps stated twice in flavonoid and JA (consolidation merged only 1 and 0), bad extracted steps (pyruvoyl->Ala, MTA->pyruvate), caffeine lumped step with 4 products.
