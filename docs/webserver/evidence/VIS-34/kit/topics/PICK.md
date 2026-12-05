# VIS-34 replacement picks

## Replacement pick (VIS-34, 2026-12-04)

Replaces the JAK-STAT pick PMC13705232 (review, stopped at Stage 1 `ambiguous_review_scope`).

| # | kind | PMCID | title | year | journal | licence | enzyme / intermediate counts | novelty grep |
|---|---|---|---|---|---|---|---|---|
| R1 | human cytokine signalling (IFN-lambda, JAK-STAT family) | PMC13399965 | Mechanisms of Differential Signal Transduction by Interferon Lambda Receptor 1 Variants | 2026 | Journal of Innate Immunity | cc by-nc 4.0 | IFNLR1 (ligand receptor), IL10RB, JAK1 77, TYK2 79, STAT1 17, SOCS 2, phosphorylat 40, HEK293 16, human iHeps (stem-cell-derived hepatocytes); human 37 | 0 hits for PMCID or "interferon" / "IFN" / "IFNLR" in any topic file, 00_PAPER.txt title, or run folder under docs/evaluation_v2 and new1203. Pathway name "Interferon lambda signaling" is new. The rejected JAK-STAT run name (new1203/jak_stat.txt) is a different family label |

Topics file: `C:/t/vis-runs/v34kit/topics/ifn_lambda.txt` (`PMC13399965 | Interferon lambda signaling | Homo sapiens`).
Seed: `seed_fulltext.py` OK, `ifn_lambda.txt PMC13399965 ... len=80016`, `DONE failures=0`.

### Why it beats the other candidates

- **PMC13399965 (chosen).** Primary research (research-article). Names the cascade step by step in prose: IFN-lambda ligand, IFNLR1/IL10RB receptor, JAK1 and TYK2 kinases, STAT1 phosphorylation, ISG transcription. The abstract centres on one pathway. Human cells (iHeps, HEK293T). Highest step coverage of the screened set (phosphorylat 40).
- **PMC13252953** (eLife, TYK2 deep mutational scan, cc by 4.0). Human, TYK2 278 mentions, but the paper is protein engineering and variant scanning; the cascade is not stepped through. Fallback.
- **PMC13661048** (eLife, JAK-STAT in breast cancer immunotherapy, cc by 4.0). Good JAK1/2 and STAT3 counts, but the framing is a single-cell and bioinformatic JAK-STAT score across tumours; phosphorylat 6. Disease-framed, not a cascade walk-through.
- **PMC13753998** (Sci Adv, STAT3 epigenomics in human macrophages, cc by-nc). STAT3 260, but the paper is about chromatin remodelling downstream of STAT3, not the signalling steps.
- **PMC13615557** (IFN-gamma JAK2/STAT1, Sjogren's). Clean ligand-to-STAT1 chain, but the study is murine (MRL/lpr mice) and ferroptosis-framed. Rejected for organism.
- **PMC13602238** (PHPT1/Ocnus, JAK/STAT). Drosophila. Rejected for organism.
- **PMC13422308, PMC13034718, PMC13564740** (oncology JAK-STAT papers). Disease-framed, low phosphorylation mentions; not used.

### Caveats

- The pathway is IFN-lambda signalling, which runs through JAK1/TYK2 and STAT1/STAT2. It is a JAK-STAT-family cascade, not the JAK-STAT pathway review the brief named first. If the PO needs the generic JAK-STAT label, this paper will still match on JAK/STAT terms.
- Licence is cc by-nc 4.0 (no-commercial). This matches the precedent set for the artemisinin pick (cc by-nc-nd). Mining is fine; commercial redistribution is not.
- Mixed systems: stem-cell-derived hepatocytes and HEK293T overexpression. The human steps are present, but some data come from transfected cells.
- Stage 0 pathway name is short and generic ("Interferon lambda signaling", no disease or "in X" qualifier), per the scope-conflict rule.
