# Overnight scores, 2026-12-18/19 (slim, branch slim/build-kdfkfd)

Gold steps found against PathBank, per row and in total, for each rerun. A gold step counts as found when one run step
has a gold main input and a gold main output (`slim/tests/set/score.py`). "Extra" = run steps (stated or filled) that
match no gold step; `possible` (dashed) steps are not scored. A row passes at 50% found. PathBank is off as a source in
every scored run. Model answers are cached, so a rerun mostly shows the effect of code changes (Stage 1 still varies a
little between identical runs).

Run outputs: `all32.out` (first 32-row run, code at 94fd56eb) and `final32.out` (final code, f2091e70), both in this
folder. Wrapper: 0 surviving processes on both.

## The original 12 rows (139 gold steps)

| Row | Baseline (job 13) | After job 14 | After jobs 15-17 | After jobs 18-19 | 32-row run (jobs 20-24) | Final (job 25) |
|---|---|---|---|---|---|---|
| shikimate | 6 | 6 | 6 | 6/7 | 7/7 | 7/7 |
| caffeine | 4 | 5 | 5 | 4/12 | 6/12 | 6/12 |
| spermidine | 3 | 3 | 3 | 3/5 | 3/5 | 3/5 |
| aba | 3 | 3 | 3 | 3/5 | 3/5 | 3/5 |
| catecholamine | 2 | 2 | 4 | 4/4 | 4/4 | 4/4 |
| carotenoid | 0 | 0 | 0 | 0/41 | 4/41 | 4/41 |
| carnitine | 1 | 1 | 4 | 4/5 | 4/5 | 4/5 |
| taurine | 0 | 0 | 0 | 6/9 | 6/9 | 6/9 |
| histamine | 2 | 2 | 3 | 7/18 | 4/18 * | 4/18 |
| creatine | 1 | 1 | 1 | 3/3 | 3/3 | 3/3 |
| urea | 4 | 4 | 4 | 5/9 | 5/9 | 5/9 |
| heme | 9 | 9 | 9 | 9/21 | 10/21 | 10/21 |
| **Total** | **35 (25%)** | **36 (26%)** | **42 (30%)** | **54 (39%)** | **59 (42%)** | **59 (42%)** |

\* Histamine 7 -> 4 is the stricter scorer of job 22, not a worse run (see below).

## All 32 rows (292 gold steps)

| key | input | 32-row run (found / extra) | Final (found / extra) | % found, final | pass |
|---|---|---|---|---|---|
| shikimate | PMID 38170905 | 7/7 / 40 | 7/7 / 40 | 100% | yes |
| caffeine | PMID 22293536 | 6/12 / 0 | 6/12 / 0 | 50% | yes |
| spermidine | PMID 19603518 | 3/5 / 8 | 3/5 / 8 | 60% | yes |
| aba | PMID 30463231 | 3/5 / 11 | 3/5 / 11 | 60% | yes |
| catecholamine | PMID 31390824 | 4/4 / 2 | 4/4 / 2 | 100% | yes |
| carotenoid | PMID 33530294 | 4/41 / 11 | 4/41 / 11 | 10% | no |
| carnitine | by name | 4/5 / 10 | 4/5 / 10 | 80% | yes |
| taurine | by name | 6/9 / 3 | 6/9 / 3 | 67% | yes |
| histamine | by name | 4/18 / 7 | 4/18 / 7 | 22% | no |
| creatine | by name | 3/3 / 2 | 3/3 / 2 | 100% | yes |
| urea | by name | 5/9 / 7 | 5/9 / 7 | 56% | yes |
| heme | PMID 32121449 | 10/21 / 4 | 10/21 / 4 | 48% | no |
| glutathione | PMID 22995213 | 8/12 / 13 | 8/12 / 13 | 67% | yes |
| folate | PMID 20814827 | 1/15 / 14 | 1/15 / 14 | 7% | no |
| cysteine | PMID 29530337 | 1/9 / 12 | 1/9 / 12 | 11% | no |
| b6 | PMID 2192606 | 1/12 / 5 | 1/12 / 5 | 8% | no |
| omega3 | PMID 25774650 | 0/13 / 2 | 0/13 / 2 | 0% | no |
| choline | PMID 20650897 | 1/6 / 2 | 1/6 / 2 | 17% | no |
| gibberellin | PMID 18173378 | 0/6 (failed) | 0/6 (failed) | 0% | no |
| kdo | PMID 18503041 | 1/5 / 2 | 1/5 / 2 | 20% | no |
| plastoquinol | PMID 20400515 | 1/5 / 1 | 1/5 / 1 | 20% | no |
| phaseic | PMID 24273463 | 0/8 (failed) | 0/8 (failed) | 0% | no |
| pantothenate | by name | 2/9 / 0 | **6/9 / 0** | 67% | yes |
| ketone | by name | 5/6 / 15 | 5/6 / 15 | 83% | yes |
| thiamine | by name | 4/4 / 15 | 4/4 / 15 | 100% | yes |
| phytanic | by name | 0/4 (failed) | 0/4 (failed) | 0% | no |
| sulfate | by name | 0/8 (failed) | 0/8 (failed) | 0% | no |
| pterin | by name | 1/8 / 12 | 1/8 / 12 | 12% | no |
| farnesene | by name | 0/6 (failed) | 0/6 (failed) | 0% | no |
| galactose | by name | 0/5 (failed) | **3/5 / 18** | 60% | yes |
| epoxysqualene | by name | 0/5 (failed) | 0/5 (failed) | 0% | no |
| phylloquinol | by name | 4/7 / 7 | 4/7 / 7 | 57% | yes |
| **Total** | | **89/292 (30%), 205 extra, 13 pass** | **96/292 (33%), 223 extra, 15 pass** | | |

The 20 new rows alone: 30/153 -> 37/153 (24%).

## What changed and why

- Job 18: the KEGG module is chosen by the organism's genes (histamine got M00045 instead of the wrong M00026: 3 -> 7).
  A plain "pathway" module fits a biosynthesis name (creatine M00047: 1 -> 3). Map reactions on a route to the target
  are steps, in KEGG's direction, with an organism gene (taurine 0 -> 6). A module step the organism has no gene for
  stays possible (caffeine R07957: 5 -> 4, see decisions).
- Job 19: ATP/ADP/AMP spelled out are currency in the scorer, so carbamoyl phosphate synthetase matches (urea 4 -> 5).
  Mitochondrial matrix spellings join "mitochondrion", so one transport instead of two.
- Job 20: 20 more test rows with gold built from the PathBank DB (`tests/set/gold_from_db.py`): 10 human, 10
  Arabidopsis; 10 PMID, 10 by name. Two picks whose every step was UDP/FAD-based were swapped out.
- Job 21: KEGG connect. When the paper names two compounds that one KEGG reaction joins (RCLASS main pair) and no step
  joins them, the reaction is added if the organism has a gene for it. Shikimate 6 -> 7, heme 9 -> 10. Direction comes
  from our own steps, else the step stays possible.
- Job 22: the scorer treats group carriers (SAM/SAH, PAPS/PAP, UDP, FAD, FMN, CTP/CMP, quinones, ferredoxin) as
  currency. One run step had matched up to 4 gold steps through them. Histamine 7 -> 4: three gold methylations had
  matched only through SAM -> SAH (the run has protein methylation, not free histidine/histamine/carnosine).
- Job 23: when the pathway name finds no KEGG module, modules holding two or more of the pathway's compounds are used
  for the skipped-step check, each limited to steps between the paper's own. Genes are checked per module step by
  ortholog, so KEGG's bacterial CrtI branch is not added to Arabidopsis. Carotenoid 0 -> 4.
- Job 24: a paper name like "1-methylxanthine (1X)" is looked up by its long name. Caffeine 4 -> 6.
- Job 25: on a KEGG map, a target that is itself currency (CoA) was stripped from every reaction, so nothing "made" it;
  with two targets ("pantothenate and CoA") one blocked the other; and KEGG find returns nothing for "d-galactose".
  Now the target is never skipped, each target gets its own route search, and the find drops a D-/L- prefix.
  Pantothenate 2 -> 6 (PPCDC, PPAT, DPCK, and PANK on pantetheine now filled), galactose failed -> 3/5 (module M00632).
  Galactose carries 18 extra steps, most from an unrelated paper its name search brought in (ERRORS.md A13).

## Why the 20 new rows score low (read from the outputs)

- Abstract only, no free full text (b6, omega3, choline, plastoquinol, gibberellin, phaseic): the model finds 0-6
  steps. Gibberellin and phaseic found none, so the run failed. A PDF would fix these; code cannot.
- The PathBank PMID is about another part of the pathway (folate: methionine cycle; cysteine: glutathione and H2S;
  pterin: molybdenum cofactor). The run draws what the paper says; the gold steps are not in it.
- By-name search finds no paper with the exact PathBank name in its title or abstract, and KEGG/Reactome have no frame
  for the name ("Sulfate and sulfite metabolism", "Phytanic acid peroxisomal oxidation"), so the run stops. Farnesene
  and epoxysqualene found papers, but none passed the relevance check.
- Gibberellin A12: KEGG module M00927 exists but is not used. Its product is written "GA12", and its K04122/K04123
  lines each hold 3 reactions in sequence, which the frame would read as alternatives. Not fixed (would add wrong steps).

## Decisions left for the PO

1. Test rows: several PathBank PMIDs are weak (abstract only, or about another part of the pathway). Give PDFs, pick
   other PMIDs, or keep them as hard cases?
2. By-name search needs the exact pathway name in a title or abstract. Loosen it (more papers, more noise: galactose's
   search already pulled in an unrelated paper with 12 stated steps), or keep strict?
3. Should the scorer accept a reversed step? The gold writes urocanase backwards (histamine).
4. Caffeine R07957 stays possible: KEGG lists only a bacterial EC, though human CYP1A2 does the step.
5. Raise KEGG map limits (MAP_CAP 25, BACK 4)? Pantothenate's first step (PANK, R03018) needs both; more map steps
   could also mean more extra steps.
6. Job 21: a KEGG connect step the pathway cannot orient stays possible. Job 23: module steps with no ortholog gene are
   left out, not kept as possible. Keep both?
7. On maps, KEGG's written direction is trusted (ERRORS.md A14: MAT R00177 would be read as making methionine;
   galactose R01103 is drawn backwards and solid). Fix next?
8. D7, the quote check: should a failed quote check downgrade a step?
9. "Lactic acid" gets the (R) form; ChEBI "first of N" fallback; 1-methylxanthine gets the structureless CHEBI:68443
   instead of 68444.
10. The scorer does not compare synonyms or Greek letters, so zeta-carotene steps get no credit.
11. PathBank's compound-id lookup still supplies ids in scored runs (it adds no steps). Keep?
12. Overlapping rows (phaseic/aba, farnesene/epoxysqualene) and PathBank gold data errors (b6 step 5) are kept as is.
13. Plant Reactome is untested (its search returns HTTP 500). CORE waits for its key.
