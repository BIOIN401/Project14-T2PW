# VIS-34 picks (new1203)

Enzyme counts = occurrences of the named enzyme or intermediate in the PMC fullTextXML body (script: C:/t/vis-runs/scratch/sm-m/vis34/fulltext.py).

| # | kind | PMCID | title | year | journal | licence | enzyme / intermediate counts | novelty grep |
|---|---|---|---|---|---|---|---|---|
| 1 | amino-acid or cofactor biosynthesis | PMC12642757 | Competitive fitness of Staphylococcus aureus against nasal commensals depends on biotin biosynthesis and acquisition | 2025 | The ISME Journal | cc by | BioA 3, BioB 4, BioC 1, BioD 3, BioF 3, BioW 3, pimeloyl 10, KAPA 4, biotin synthase 2 (19 named steps/enzymes) | 0 hits for PMCID or biotin in topics/runs/night1202. One 00_PAPER.txt hit under runs_smoke/ABANDONED-search-based-staging-2026-09-07_2318 (PMC12704756, ferritin-like diiron oxygenase) matched on the word "biotin" in its text only, not a biotin-pathway run |
| 2 | plant or microbial secondary metabolite | PMC12022088 | Dihydroartemisinic acid dehydrogenase-mediated alternative route for artemisinin biosynthesis | 2025 | Nature Communications | cc by-nc-nd | ADS 16, CYP71AV1 15, DBR2 19, ALDH1 17, ADH1 17, dihydroartemisinic 6, artemisinic aldehyde 2 | 0 hits (PMCID, artemisinin in topics/runs/night1202) |
| 3 | human signalling | PMC13705232 | JAK-STAT Signaling: Mechanisms and Therapeutics in Stem Cell Biology | 2026 | International Journal of Molecular Sciences | cc by | JAK1 10, JAK2 13, JAK3 2, TYK2 2, STAT1 3, STAT3 91, STAT5 17, SOCS 6 | 0 hits (PMCID, JAK-STAT in topics/runs/night1202) |
| 4 | drug metabolism | PMC13246723 | Development of an adult whole-body PBPK model of irinotecan and its metabolites for predicting UGT1A1/CYP3A-mediated drug-drug interactions | 2026 | Frontiers in Pharmacology | cc by | UGT1A1 35, CES1 9, CES2 6, CYP3A4 8, SN-38 86, APC 29, carboxylesterase 7 | 0 hits (PMCID, irinotecan in topics/runs/night1202; irinotecan appears in no run folder) |
| 5 | cycle | PMC13252948 | Urea cycle dysregulation and arginine pathways in the pathogenesis of NAFLD and NASH (Review) | 2026 | International Journal of Molecular Medicine | cc by-nc-nd | CPS1 71, OTC 36, NAGS 12, ASS1 25, ASL 15, ARG1 25, ornithine 44, citrulline 16, argininosuccinate 12 | 0 hits (PMCID, urea cycle in topics/runs/night1202) |

## Why these over the fallbacks

- **Riboflavin (first choice) dropped.** The only candidate with the enzyme steps in prose, PMC12542839 (review of riboflavin regulation and overproducers), is already in `runs_verify/2026-09-06_1425/papers/` and in the ABANDONED staging folder, so the pathway has been run. Fallback **biotin** taken. PMC12642757 has the fuller step coverage (pimeloyl-ACP, KAPA, BioA/B/D/F/W) of the two biotin candidates. The other, PMC13209338 (Brucella BioA study), is BioA-centric (122 BioA mentions) and reads as a virulence paper. Not used.
- **Artemisinin.** PMC12022088 names the full late pathway (ADS, CYP71AV1, DBR2, ALDH1, ADH1) in prose. The single-nucleus transcriptomics paper (PMC12484641) is expression-led, so it was not used.
- **JAK-STAT.** The first-choice pick is a general mechanism review. Its emphasis is stem-cell biology, which is a caveat (see below). Other 2026 JAK-STAT hits are disease-specific (breast cancer, asthma, COVID autoimmunity), so they were not used.
- **Irinotecan.** The first-choice pick is a PBPK modelling paper rather than a metabolism review. It names UGT1A1, CES1/2, CYP3A4, SN-38, APC step by step. The delayed-diarrhoea review (PMC13516888, UGT1A1 17, CES2 12, SN-38 31) is an alternative. Its mechanism focus is toxicity, so it was not used.
- **Urea cycle.** PMC13252948 has the full cycle (CPS1, OTC, NAGS, ASS1, ASL, ARG1) in prose, but it is a disease review (NAFLD and NASH). The primary paper PMC13562413 (FoxO regulates Ass1) is regulation-led. The aging-liver ammonia review (PMC13387739) names only CPS1 10 and OTC 2, so it was not used.

## Caveats (uncertain)

- Pick 3 (JAK-STAT) is a stem-cell-framed review. The pathway steps are generic, but a reviewer may judge it narrow.
- Pick 4 (irinotecan) is a modelling paper, so its pathway prose is partly quantitative.
- Pick 5 (urea cycle) is disease-framed. The cycle steps are present, but the paper focuses on NAFLD and NASH pathogenesis.
- Pick 2 is cc by-nc-nd (no-derivatives licence). Read-only mining is fine; redistributing derivatives is not.
- The Europe PMC search endpoint returned 503 once early in the session and then recovered. No picks were affected.
- Novelty checks used keyword grep on topics, runs_papers, runs_verify, runs_smoke, runs_validation and C:/t/night1202-out. Keyword counts were high for generic words (for example STAT 4050 files), so only topic files, run-folder names and 00_PAPER.txt titles were treated as pathway hits.
