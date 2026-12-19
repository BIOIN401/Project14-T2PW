# Test set: does the PMID cover the gold?

Job 32 (repair round). Analysis only; gold and `set.csv` unchanged. Scripts and caches: `C:/t/slimfetch/j32/`.

## How measured

- Gold steps come from `slim/tests/gold/<PW id>.json` (the files `score.py` reads).
- Main compounds of a step: the names on each side minus the `CURRENCY` list in `score.py`. A side that is all currency keeps all its names.
- The text is the paper file the last run saved. Over 5 000 characters counts as full text, under that as abstract.
- A compound is mentioned if its name, or a synonym or id-linked name from that run's `pathway.json`, appears after the scorer's name normalising ("-ic acid" read as "-ate", THF as tetrahydrofolate).
- **Lenient:** a step is covered when at least one main compound on each side is mentioned.
- **Strict:** a step is covered only when every main compound on both sides is mentioned.
- Flag: under 40% on either count, or a clearly different part of the pathway. Strict is the number to trust.
- Limit: a mention test, not proof the paper states the reaction; abstract rows (1 000 to 2 000 characters) understate the paper.

## Table

| key | pmid | text | gold | lenient | strict | flag, fix |
|---|---|---|---|---|---|---|
| shikimate | 38170905 | full | 7 | 7 (100%) | 7 (100%) | ok |
| caffeine | 22293536 | full | 12 | 8 (67%) | 8 (67%) | ok |
| spermidine | 19603518 | full | 5 | 4 (80%) | 4 (80%) | ok |
| aba | 30463231 | full | 5 | 3 (60%) | 3 (60%) | ok |
| catecholamine | 31390824 | full | 4 | 4 (100%) | 4 (100%) | ok |
| carotenoid | 33530294 | full | 41 | 0 (0%) | 0 (0%) | FLAG, topic: light regulation; names only phytoene, lycopene. (c) leave |
| heme | 32121449 | full | 21 | 13 (62%) | 12 (57%) | ok |
| glutathione | 22995213 | full | 12 | 8 (67%) | 8 (67%) | ok |
| folate | 20814827 | full | 15 | 10 (67%) | 7 (47%) | ok on both; not used as an argument |
| cysteine | 29530337 | full | 9 | 4 (44%) | 3 (33%) | FLAG: lenient 44% is above the cut, strict 33% is below; topic is neuronal redox. (c) leave |
| b6 | 2192606 | abstract | 12 | 4 (33%) | 4 (33%) | FLAG, abstract only; salvage and catabolism, no de novo steps. Decision 1 or 2 below |
| omega3 | 25774650 | abstract | 13 | 0 (0%) | 0 (0%) | FLAG, abstract only. Unverified swap, below |
| choline | 20650897 | abstract | 6 | 4 (67%) | 4 (67%) | ok |
| gibberellin | 18173378 | abstract | 6 | 0 (0%) | 0 (0%) | FLAG, abstract only. (c) leave, no candidate found |
| kdo | 18503041 | full | 5 | 3 (60%) | 3 (60%) | ok |
| plastoquinol | 20400515 | abstract | 5 | 1 (20%) | 1 (20%) | FLAG, abstract only; one enzyme. PO decision 3 |
| phaseic | 24273463 | abstract | 8 | 0 (0%) | 0 (0%) | FLAG, topic: ABA synthesis, gold is ABA catabolism. (c) leave |
| carnitine (5), taurine (9), histamine (18), creatine (3), urea (9), pantothenate (9), ketone (6), thiamine (4), phytanic (4), sulfate (8), pterin (8), farnesene (6), galactose (5), epoxysqualene (5), phylloquinol (7) | none | n/a | as shown | n/a | n/a | n/a, gold normal |

## Flagged rows: seven

Six are under 40% on both counts (carotenoid, b6, omega3, gibberellin, plastoquinol, phaseic). Cysteine is the seventh: 44% lenient, 33% strict, and a different focus (neuronal redox). It is flagged and the proposal is to leave it. Five of the six are abstract-only in the run, so part of the gap is missing full text.

- **b6:** strict and lenient agree, 4/12. Covered: pyridoxamine -> pyridoxal, pyridoxine -> pyridoxal, pyridoxal -> 4-pyridoxic acid, PLP -> pyridoxal. The paper has no de novo, phosphorylation or bacterial steps.
- **plastoquinol:** only solanesyl-PP + homogentisate -> MSBQ is covered.
- **omega3 swap (unverified):** PMID 32013225 (desaturases review, 2020). Abstract 0/13. Open full text 6/13 strict (and lenient). Not checked that the fetcher can retrieve it.
- **carotenoid:** the paper names phytoene and lycopene only; gold has 41 mostly cis-isomer steps. Titles that fit, unverified: 22582030, 25578273 (abstracts 0/41, full text not open).
- **gibberellin, phaseic:** several PubMed searches found no abstract covering more than 1 step. Phaseic gold shares its first five ABA-synthesis steps with the `aba` row.

## Folate

Folate scores 10/15 lenient and 7/15 strict. The lenient count is generous: "methionyl" appears 0 times in the text. Run score was 7% found. This is unproven, likely partly the PMID and partly the pipeline. Folate is not used as an argument either way.

## Proposed changes for the product owner

1. **b6 (decide first):** (i) keep the row as a hard case, or (ii) swap the PMID. 38542149 (PNPO, 2024) covers 8/12 strict on its abstract and 9/12 on open full text, but it is a narrow enzyme paper. Not verified for the fetcher.
2. **omega3:** swap 25774650 for 32013225 only after confirming the fetcher gets its full text (unverified; 6/13 strict).
3. **Scoring subset (not neutral):** scoring only the covered steps of b6 (4 of 12) or plastoquinol (1 of 5) narrows the denominator and raises the pass rate. Plastoquinol with one step would be a one-step test. Needs an explicit PO decision; the default is no subset.
4. **carotenoid, gibberellin, phaseic, cysteine:** leave; no verified better PMID.
5. No gold file changes proposed.
