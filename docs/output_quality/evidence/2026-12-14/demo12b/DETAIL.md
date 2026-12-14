# DEMO12b detail (items 76-81, test build cb7e97ea; reruns of 65, 66, 69, 71, 72, 75)

## 76 catecholamine (PMID 31390824): FAIL, Stage 1 empty
- Evidence: out/llm_raw_responses.jsonl: all 18 "Stage 1 extraction" calls returned the literal `{}` (finish_reason stop, status ok, 2 chars, 3 completion tokens) on 6 prompts of 14.8k-38.8k tokens; the first preprocessor call also returned `{ }`. out/LEG_TRACE.jsonl: every one of those calls was served by provider **Amazon Bedrock**. Item 65 (earlier run) and item 77 (this batch) were served by provider **KT** and returned 3-6k completion tokens. Same model id (google/gemma-4-31b-it) in all.
- So: provider routing, not the paper, not parse, not our code. The ladder ended with terminal_reason identical_empty_response, so retries re-asked the same provider and got the same `{}`.
- F27 was NOT exercised: the run never reached prefreeze/mapping. F27 is still unproven on the real catecholamine paper.

## 77 abscisic acid (PMID 30463231): PASS (678 s)
- F26 visibly worked as a gate change: item 66 died at validate_post_remap on UGT71B7; now the run passes (gate_errors 0).
- But UGT71B7 was NOT kept: removed_entity_report lists UGT71B7, UGT71B8 (protein_missing_external_identity) and their complexes; the SBML records them as t2pw:omission rows (kind reaction_actor / entity). They are not drawn (UGT71B6 appears 4x in the SVG, B7/B8 0x). The "no database id" legend item in the SVG is a legend entry, not a UGT71B7 node. AtBG1 also dropped (degree_zero_after_quarantine), AIT1 lost its location. The step "ABA -> ABA-GE" keeps UGT71C5 and UGT71B6.
- PathBank: Arabidopsis ABA pathway PW012879 "Abscisic Acid Biosynthesis" (species 4, 5 steps, 6 enzymes). Others: PW012894 ABA Glucose Ester Metabolism (Arabidopsis; our ABA<->ABA-GE rows relate to it, not counted), PW124588 (species 136, not Arabidopsis).
  Counting synonyms by hand (compare.py marks 2 of 5, it misses abscisic aldehyde = ABA-aldehyde):
  - violaxanthin -> neoxanthin: matched (ours violaxanthin -> trans-neoxanthin, ABA4)
  - neoxanthin -> 9'-cis-neoxanthin: MISSING (isomerase step absent; our NCED row starts at 9-cis-neoxanthin)
  - 9'-cis-neoxanthin -> xanthoxin: matched (NCED3/2/5/6/9; row lumps 9-cis-violaxanthin too)
  - xanthoxin -> abscisic aldehyde: matched (ABA2)
  - abscisic aldehyde -> ABA: matched (AAO3)
  Match 4 / missing 1 / extra 5 (ZEP zeaxanthin->violaxanthin; ABA->ABA-GE; ABA-GE->ABA; ABA->phaseic acid; phaseic acid->DPA). Transports: ours 5 (xanthoxin plus 4 ABA ABCG25/40/31/30), PathBank 1 (xanthoxin) matched, 4 ABA transports extra. Before (OQ-HANDOFF 12-12): 4/5 on the older run.
- Enzymes on steps: 8 of 9 reactions carry an enzyme; phaseic acid -> DPA has none (PathBank enzymes matched by role: neoxanthin synthase~ABA4, NCED, xanthoxin dehydrogenase~ABA2, AAO3; neoxanthin isomerase absent).
- Rhea: 0 steps added (expanded 0, "no further supported content remained at the freeze seam"); 1 step anchored, RHEA:32443 on the ZEP step (adds hydron and water); the SVG shows 8 "added from Rhea" marks, all that step. rhea_answers 26/18 in the fill report.
- Drawing: SERVER drawing: svg 87 kB (1615x1554), html 88 kB, sbml 375 kB, 200s, empty watcher note.

## 78-81: name mode, still FAIL. F28 in effect (queries from C:/t/oq/F4/data/rag_index/acquire_cache, written at run time)
Queries seen: `TITLE_ABS:"Creatine synthesis" AND "Homo sapiens"` with NCBI `("Creatine synthesis"[tiab]) AND Homo sapiens[Organism]`; same shape for GABA shunt and Urea cycle. So F28 was active.

| item | before (paper, run) | now (paper) | F28 changed the pick? | why it still fails |
|---|---|---|---|---|
| 78 serotonin/melatonin | 69: 60 candidates under the old query (tryptophan reviews etc.), none accepted, 201 s, "no open-access full text" | NO candidates: no cache file was persisted (zero-result searches are not cached) and the item failed in <1 min with the same message | yes, for the worse: the exact phrase "Serotonin and melatonin synthesis" in title/abstract matches nothing (inferred from the missing cache; my live Europe PMC check timed out) | wrong message too: "no open-access full text" when the truth is "no search hit"; not recoverable by name phrase |
| 79 creatine | 71: PMC9782831 | PMC9782831 (title in the cache: "GAMT facilitates tumor progression via inhibiting p53 in clear cell renal cell carcinoma"; DETAIL of demo12 called it a fisetin review, that label looks wrong) | no. New ranking has creatine papers first (GAMT deficiency, "Creatine metabolism ... rainbow trout", "Creatine Downregulates Its Own Biosynthesis", at position 23 even "Creatine synthesis in the skeletal muscle: the times they are a-changin'"), but the first 11 were not taken and #11 (PMC9782831) was | Stage 0: multi_example_review, selected_example empty, skipped after 7.7 s (ambiguous_review_scope) |
| 80 GABA shunt | 72: PMC10362065 | PMC10362065 ("GABA shunt metabolism drives smoking-related peri-neuronal brain metastasis ...", candidate #1 of 3; #0 a metagenomics paper skipped) | no | it is a real GABA-shunt-in-title paper but a cancer biology paper: Stage 1 got 49 entities, 24 proteins, 13 compounds, 0 reactions, 0 Stage-0 pathways -> no_reactions (126 s) |
| 81 urea cycle | 75: PMC13578304 | PMC13578304 (MIC13 cristae/ fibrotic remodelling; candidate #6 of 12; #0-5 incl. CAT1, ASS1 variants, an insect paper were skipped) | no | paper only mentions the urea cycle in the abstract: Stage 1 1 compound, 1 protein, 0 reactions -> no_reactions (92 s) |

F28 changed ranking/candidate lists (we cannot diff against the pre-F28 lists for 79-81, the older caches are not in this cache dir) but the accepted paper was the same in 3 of 3 cases where a paper was found; in the fourth it removed all candidates.
Why: TITLE_ABS only requires the phrase in the abstract, which a mention-only paper has; the screen then skips the earlier hits (no full text, wrong organism etc.) and takes the first eligible. There is no check that the paper describes the pathway steps.

## New bugs
1. Provider outage mode: a provider (Amazon Bedrock) returns `{}` with status ok on every Stage-1 call; retries and the 3-chunk ladder re-ask the same provider (identical_empty_response); no provider fallback/exclusion. Killed item 76 in 34 s with a misleading "structurally empty payload" message. Fix: on identical empty response retry with a different provider (OpenRouter provider ignore/order) before failing.
2. Zero search hits is reported as "no open-access full text found" (item 78); also no per-candidate skip reasons are shown.
3. Exact-phrase TITLE_ABS on the full user name can return zero (serotonin); no fallback to the unfenced query or to individual words.
4. Name mode still accepts a paper that merely mentions the pathway (GABA shunt cancer paper, urea cycle MIC13, creatine GAMT ccRCC). Needs an abstract-level "describes the steps" screen or a reaction-count pre-check before spending 2 minutes of AI calls.
5. ABA: UGT71B7/B8 are silently omitted (only as SBML t2pw:omission rows, not in the drawing) rather than kept with a no-id note; AtBG1 dropped; neoxanthin -> 9-cis-neoxanthin isomerisation and PathBank's missing enzymes (neoxanthin isomerase) absent; 4 extra ABA transports; phaseic acid -> DPA has no enzyme.
