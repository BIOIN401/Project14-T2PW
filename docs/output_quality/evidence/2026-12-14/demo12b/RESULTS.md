# demo12 failures rerun, 2026-12-14

The six pathways that failed in the overnight demo12 batch were rerun on the test build (port 8811), one at a time, from 11:30 to 11:55.

- **Code:** cb7e97ea on oq/integration. It adds three fixes:
  - F26: the post-remap gate honours strict_db.
  - F27: two spellings proven to be one PathBank compound are merged.
  - F28: the pathway name is searched in title/abstract only.
- **Flags:** unchanged in start.sh: CONSOLIDATION, POSSIBLE_STEPS, NCBI_FULLTEXT, RHEA_EXPANSION, RHEA_ANCHORING, ID_REJECT.
- **Result:** 1 of 6 now passes. The full detail is in `DETAIL.md`.

## Results

PathBank step matches count synonyms and lumped steps, using the same method as demo12.

| # | Pathway | Before (demo12) | Now | Why | PathBank matched / missing / extra | Drawing |
|---|---|---|---|---|---|---|
| 1 | Catecholamine biosynthesis (human, PMID 31390824) | fail: two spellings of 2-oxoglutarate | **fail**, at an earlier stage | All 18 Stage-1 calls returned `{}`, all served by the provider Amazon Bedrock. The earlier runs, served by another provider, returned 3-6k tokens. The run never reached the F27 code | - | none |
| 2 | Abscisic acid (Arabidopsis, 30463231) | fail: id-less UGT71B7 | **pass** (678 s) | F26 removed the refusal | 4/1/5 against PW012879 (5 steps). Neoxanthin to 9'-cis-neoxanthin is missing. 8 of 9 steps have an enzyme | server |
| 3 | Serotonin and melatonin (human, by name) | fail: no usable full text | **fail** | The exact title/abstract phrase found 0 papers. F28 made this one worse | - | none |
| 4 | Creatine (human, by name) | fail | **fail** | Same paper as before (GAMT in renal cancer), skipped as an ambiguous review scope | - | none |
| 5 | GABA shunt (human, by name) | fail | **fail** | Same paper as before (cancer metastasis): 0 reactions | - | none |
| 6 | Urea cycle (human, by name) | fail | **fail** | Same paper as before (MIC13, mentions the cycle only): 0 reactions | - | none |

Rhea: abscisic acid gained no steps. One step was anchored: ZEP, RHEA:32443, which added a hydron and water.

## Did the three fixes work?

- **F26: partly.** Abscisic acid is no longer refused. But UGT71B7 and UGT71B8 are dropped (`protein_missing_external_identity`). They appear only as omission rows in the SBML and are not drawn, so the "no database id" note does not show for them. Some quarantine path still runs with the strict identity rule (see bug 5).
- **F27: not exercised.** The catecholamine run stopped at Stage 1, before it reached the fixed code, so the fix is unproven on the real paper.
- **F28: active, but it did not change the papers chosen.** The queries did use `TITLE_ABS:"..."` and `[tiab]`. Creatine, GABA shunt and urea cycle still got the same paper, because that paper's abstract also contains the phrase. Serotonin/melatonin now finds no paper at all.

A correction to demo12: the creatine paper is "GAMT facilitates tumor progression via inhibiting p53 in ccRCC", not a fisetin review.

## New bugs, logged for after the Dec 17 reset

1. When one AI provider returns `{}` every time, the retries go back to the same provider, and the run dies after 34 s with a misleading "structurally empty payload" message (catecholamines). The retries should switch provider, or the run should report a provider outage.
2. A search with zero hits is reported as "no open-access full text found", and the reasons each candidate was skipped are not shown.
3. An exact-phrase title/abstract search can return 0 hits, and there is no fallback to a looser query (serotonin/melatonin).
4. Runs from a pathway name still pick papers that only mention the pathway. Nothing checks that a paper describes steps before about 2 minutes of AI calls are spent on it. Candidates need a relevance check, e.g. the abstract names enzymes or reactions of the pathway, or a preference for reviews.
5. Abscisic acid: UGT71B7 and UGT71B8 are silently dropped by `protein_missing_external_identity` even though web runs use strict_db False. One quarantine route still applies the strict rule, maybe `final_payload_merge.py:556`, which hard-codes strict_db True. This needs tracing.

## For a demo

Abscisic acid can now join shikimate, spermidine/spermine, caffeine and carnitine from demo12 as a passing run. It covers 4 of 5 PathBank steps and has an enzyme on 8 of its 9 steps. The runs started from a pathway name alone are still not demo-ready.
