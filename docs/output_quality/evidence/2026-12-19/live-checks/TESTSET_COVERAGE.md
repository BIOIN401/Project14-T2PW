# Test set: does the PMID cover the gold?

Job 32. Analysis only; gold and `set.csv` unchanged. Scripts and caches: `C:/t/slimfetch/j32/`.

## How measured

- Gold steps come from `slim/tests/gold/<PW id>.json` (the files `score.py` reads).
- Main compounds of a step: the names on each side minus the `CURRENCY` list in `score.py`. A side that is all currency keeps all its names.
- The text is the paper file the last run saved (`runs/set-<key>-*/papers/pmid-<pmid>.txt`). Over 5 000 characters counts as full text, under that as abstract.
- A compound is mentioned if its name, or a synonym or id-linked name from that run's `pathway.json`, appears in the text after the scorer's name normalising ("-ic acid" read as "-ate", THF as tetrahydrofolate). Names under 5 characters need a whole-word match.
- A step is covered when a main compound on each side is mentioned. Coverage = covered / gold steps.
- Flag: under 40%, or a clearly different part of the pathway. Candidate PMIDs came from PubMed and Europe PMC searches, scored the same way on abstract and, where open, full text.
- Limit: a mention test, not proof the paper states the reaction; abstract rows (1 000 to 2 000 characters) understate the paper.

## Table

| key | pmid | text | gold | covered | % | flag, fix |
|---|---|---|---|---|---|---|
| shikimate | 38170905 | full | 7 | 7 | 100 | ok |
| caffeine | 22293536 | full | 12 | 8 | 67 | ok |
| spermidine | 19603518 | full | 5 | 4 | 80 | ok |
| aba | 30463231 | full | 5 | 3 | 60 | ok |
| catecholamine | 31390824 | full | 4 | 4 | 100 | ok |
| carotenoid | 33530294 | full | 41 | 0 | 0 | FLAG, topic: light regulation; names only phytoene, lycopene. (c) leave (see list) |
| heme | 32121449 | full | 21 | 13 | 62 | ok |
| glutathione | 22995213 | full | 12 | 8 | 67 | ok |
| folate | 20814827 | full | 15 | 10 | 67 | ok |
| cysteine | 29530337 | full | 9 | 4 | 44 | topic: neuronal redox; 44%. (c) leave |
| b6 | 2192606 | abstract | 12 | 4 | 33 | FLAG, abstract only; salvage and catabolism, no de novo steps. (b) keep 4 steps (list) |
| omega3 | 25774650 | abstract | 13 | 0 | 0 | FLAG, abstract only. (a) 32013225 (see list) |
| choline | 20650897 | abstract | 6 | 4 | 67 | ok |
| gibberellin | 18173378 | abstract | 6 | 0 | 0 | FLAG, abstract only; no P450 steps named. (c) leave, no candidate found |
| kdo | 18503041 | full | 5 | 3 | 60 | ok |
| plastoquinol | 20400515 | abstract | 5 | 1 | 20 | FLAG, abstract only; one enzyme. (b) keep 1 step (list) |
| phaseic | 24273463 | abstract | 8 | 0 | 0 | FLAG, topic: ABA synthesis, gold is ABA catabolism. (c) leave |
| carnitine (5), taurine (9), histamine (18), creatine (3), urea (9), pantothenate (9), ketone (6), thiamine (4), phytanic (4), sulfate (8), pterin (8), farnesene (6), galactose (5), epoxysqualene (5), phylloquinol (7) | none | n/a | as shown | n/a | n/a | n/a, gold normal |

## Details for flagged rows

- **b6, keep:** pyridoxamine -> pyridoxal, pyridoxine -> pyridoxal, pyridoxal -> 4-pyridoxic acid, PLP -> pyridoxal. The other 8 are de novo, phosphorylation and bacterial degradation steps. Alternative (a): 38542149 (PNPO, 2024) scores 8/12 on its abstract, but it is a narrow enzyme paper.
- **plastoquinol, keep:** solanesyl-PP + homogentisate -> 2-methyl-6-solanesyl-1,4-benzoquinol.
- **omega3, (a):** PMID 32013225, "Biological Role of Unsaturated Fatty Acid Desaturases in Health and Disease" (2020). Abstract 0/13, open full text 6/13 (46%). The run would need full text for it to help.
- **carotenoid:** the paper (light and plastid development) names phytoene and lycopene only. Gold has 41 steps, mostly cis-isomer and quinone-linked desaturation steps no review lists. Titles that fit: 22582030 (Arabidopsis carotenoid pathway) and 25578273 (Carotenoid metabolism in plants). Both abstracts score 0/41 and their full text is not open, so neither is verified.
- **gibberellin, phaseic:** several PubMed searches per row found no abstract covering more than 1 step. Both runs also ended as "failed, no steps". Phaseic gold shares its first five ABA-synthesis steps with the `aba` row.
- **cysteine:** the 4 steps covered are GCL, cysteine desulfhydrase, aminotransferase, and mercaptopyruvate sulfurtransferase.

## Surprises

- Five of the six rows flagged under 40% are abstract-only in the run, so part of the gap is missing full text, not a wrong PMID.
- Folate scored 7% found in the run, yet its paper covers 67% of the gold steps. That miss is the pipeline's, not the PMID's.
- No by-name row has a gold step with an empty side.

## Proposed changes for the product owner

1. omega3: swap PMID 25774650 for 32013225 only if the fetcher can get its open full text. Needs a check first.
2. b6: score only the 4 covered steps, or keep the row as a hard case.
3. plastoquinol: keep as is; or score the single covered step.
4. carotenoid, gibberellin, phaseic, cysteine: leave. No verified better PMID.
5. No change to any gold file is proposed.
