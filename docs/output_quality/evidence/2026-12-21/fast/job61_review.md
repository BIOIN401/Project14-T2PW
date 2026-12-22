**Job 61 (audit report, no code): APPROVE WITH CONDITIONS.** The counts and causes hold. Of the three proposals, only the first is worth building, and in a changed form. Fix findings 1 to 4 in RESULT.md and in the A44 text before it is committed.

**Counts:** all reproduced with `score.py`. Old runs, rows 1-9: 76 found, 183 dashed. m58, rows 1-9: 232 found, 21 dashed. Tuning rows: 405 of 672 found, 88 dashed, 179 absent. 32 rows: 204 of 289, 29, 56.
**Causes:** 15 seeded rows (11 base, 4 old) match the run files; 1 is mislabelled (finding 4).

**Proposals on top of job 60, live order** (found / extra; a late pass gives the same or within 2 extras)
| | tuning (672) | 32 rows (289) | hold (135) | 100 plant runs |
|---|---|---|---|---|
| job 60 alone | 424 / 301 | 211 / 232 | 50 / 77 | |
| 1. wider title | +11 / +5 | +2 / +4 | +2 / 0 | no step changes |
| 2. dash lone paper steps | -1 / -28 | -1 / -24 | -2 / -8 | 95 steps in 36 runs |
| 3. own map, no EC | +5 / 0 | +5 / +4 | 0 / +1 | no step changes |
| A. Reactome also gives it (mine) | +2 / 0 | 0 / 0 | 0 / 0 | not run |
| A, then 1 with a guard (mine) | +9 / +3 | +2 / +3 | +2 / 0 | not run |

**Build, in this order**
1. **A.** A step that an exactly named Reactome pathway gives is solid, unless a dashed KEGG copy came first (reactome.py:134 keeps the old status). That dashes phosphofructokinase and aldolase in Glycolysis. About one line.
2. **Proposal 1 with the existing `kegg_solid.copy_of` guard.** Without the guard, 22 steps go solid in a late pass: 13 right, 4 real but not in PathBank, 5 wrong (R00756, R01786 and R13199 run against gluconeogenesis; R01286 twice). After A, the guard refuses 4 of the 5; the 3 "found" it costs are glycolysis-direction steps that PathBank also draws in gluconeogenesis. The hop limit is not finely tuned (1 to 3 hops give +8 to +11). The gain is narrow: 3 tuning rows and cysteine.
**Do not build 2 or 3** without a product owner ruling.

**High**
1. **Proposal 3 reopens a ruling, and the report does not say so.** ERRORS A22 (job 36, ruling 1) allows a no-EC, no-KO step only if it is on the organism's own map, or is spontaneous between confirmed steps. A looser version was withdrawn then. Of the 14 steps: 10 right, 1 disputed (R02434), 2 on an unproven route (R06955, R06956), 1 from another organism (R08358, trypanothione in human).
2. **Proposal 2 dashes 22 right steps, not 2.** My labels for its 54 steps: 22 right for the pathway, 22 real neighbours, 10 not a real step. The right ones include aldolase, GlcNAc kinase, the last CMP-Kdo step and BioC in biotin. Many fail only because the paper's short name did not join the database compound. Plant sample (30 of 95, seed 6161): 3 right, 25 neighbours, 2 not a step. It goes against rules 4, 5 and 6, and the spirit of rule 3; rule 1 is not touched. Only the product owner can allow it.

**Medium**
3. **A44's totals are out of date.** "+17 / -22" and "+6 / -14" are on the base before job 60, which already takes the bile acid gain. All three on top of job 60: +16 / -23 and +6 / -15.
4. **"No organism gene" means "no gene by EC number".** The frame never tries KEGG orthologs. The project's own `gene_test` finds a gene for 12 of these steps (for example R03383, R07038, R01221): +2 / +7 tuning, 0 / +3 on the 32 rows. Most look real; low priority.
5. **Sample labels: 75 of 80 stand** against KEGG genes, modules and Reactome. R02569 (twice), R01388 and R05703 run backwards, so wrong; R00366 is a real human step. Corrected P/N/W: title with gene 4/13/3, connect 3/14/3. The no-gene groups stand: none of the 40 has a human gene in KEGG.

**Low:** the 183 old-run CSV rows give kegg.py:239 under a "1134335a" heading; on ce01af6b the test is line 265.

**Reactome claim: true but incomplete.** There is no gene test (reactome.py:134), but the pathway must have the exact name in that species' tree (reactome.py:54). Of 35 solid steps outside PathBank, none is from another organism and 8 are wrong as drawn (7 in sphingolipid, 1 in cholesterol), nearly all from name joins. A gene test would catch none; fix the joins.

**Limits:** replays only, no live rows. Plant runs are old code with job 58's demotions applied. Proposal labels are mine, from KEGG and general biochemistry. No repo lines added or removed. Every wrapper run ended with 0 surviving processes.
**Product owner:** (a) may a step the paper states be dashed because no database step touches it? I advise no. (b) Keep the A22 ruling? I advise yes. (c) I agree the next lever is the 179 absent steps.
