# Job 421 (covers 422): species evidence routes, counted on the 20 steps. Count only, no code in t2pw_slim, no commit, no model call.
Weekly usage 4% (before and after). Inputs: sample20.json (10 group A = 1-10, 10 group C = 11-20, gemma@o1 seed 421). Step facts: steps20.json (gather.py).
Live requests: KEGG only through the slim fetcher (machine-wide limit, one at a time, no refusal); Reactome ContentService and UniProt REST by plain GET.

## Verdict
| Route | Backs (A / C) | Wrong | Pass mark (4 with 0 wrong) |
|---|---|---|---|
| 1 KEGG organism map (reaction found by EC or compound pair, then organism gene of its KO on that organism's map) | 6 (6 / 0) | 0 | passes on the mark, but all 6 are group A and 2 are repeats; group C 0/10 |
| 2 Reactome inferred events | 0 (0 / 0) | 0 | no |
| 3 MetaCyc / BioCyc | 0 of 20: cannot read (403 browser check on every data page) | - | no (cannot read) |
| 4 UniRef50 + shared InterPro (job 422) | 7 (7 / 0) | 4 (n3, n5, n7, n10 wrong through a wrong homolog or a lumped step) | no: backs wrong steps |

## Route 1 per step (KEGG; organism code, reaction, organism gene on the organism map)
1 right: R01169 msm MSMEG_6247 on msm00340 (histidine to hercynine, EgtD). 2 right: R11013 msm MSMEG_6249 on msm00340.
3 does not: the only reaction for the enzyme (R01717 chorismate to isochorismate) is not this lumped step (phytyl-PP + chorismate to phylloquinone), wrong as drawn.
4 does not: no KEGG reaction joins glucose and gluconate (C00031, C00257).
5 backs, a repeat: R02110 hsa GBE1 (2632) on hsa00500; the step is the cleavage half of the branching step 7.
6 does not as written: CysG reactions R03194 and R03947 are on eco00860 (b3368), but the step lumps two products (one a side product of another enzyme). Unclear.
7 right: R02110 hsa 2632. 10 backs, a repeat of 7.
8 does not: R09737 (EC 2.1.1.201, ubiquinone) has ath gene AT5G57300, but that is another pathway; R09736 (demethylmenaquinol, EC 2.1.1.163) has no ath gene.
9 right: R08973 (TRIBOA-glucoside to DIMBOA-glucoside) zma 100147731 on zma00402 and zma00999.
11 to 20 (group C): 0 of 10. Organism genes by KO of the reaction: none for all ten (n11, n16, n17, n19, n20 have no KO at all). Ten of ten "does not".
Group A 6 (right 4: 1, 2, 7, 9; repeat 2: 5, 10). Group C 0. Wrong 0. The reaction was found by EC or compound pair; the route adds nothing for C.
Note: 1 and 2 already carry KEGG msm gene notes in the run; what they lack is the reaction record, found here by EC and the hercynine id.

## Route 2 Reactome
Species of the 20: M. smegmatis, P. aeruginosa, Z. mays, C. sativa, S. erythraea, P. rubens: none in Reactome (9 steps: 1,2,4,9,13,14,15,17,18). Arabidopsis (3,8,16,19,20) and E. coli (6,11,12) are in the species list but not in the inferred set (main species, 16, none of them); searches with the species filter returned no event of that species (ids R-ATH or R-ECO: none; R-ATH-3322057 is 404). Homo sapiens (5,7,10) is curated, not inferred: GBE1 branch-formation events exist (R-HSA-3322057, 3322005, 3322016), which would back 7 only as curated human, not as an inferred event. Inferred count 0 of 20 (A 0, C 0).

## Route 3
https://biocyc.org and https://metacyc.org home pages load, every object, gene and web-service page (META, ARA, getxml) answers 403 "Checking your browser". Not solved, not worked around. 20 of 20 cannot read.

## Route 4 (job 422): reviewed enzyme by EC, its UniRef50 cluster (uniref search, identity 0.5), members of the species by UniProtKB query uniref_cluster_50 plus taxonomy (same clusters as the members endpoint, paged 25), shared InterPro id (any type, so lenient)
Backed 7: 1, 2, 9 (the species' own reviewed enzyme, no homology needed; 9 also backs via ZRP4 paralogs of the family); 3 (ICS1/ICS2 are real but the step is lumped, wrong); 5, 7, 10 (the run lists EC 2.4.1.17, so reviewed UDP-glucuronosyltransferases of human share domains: wrong enzyme; GBE1 Q04446 also backs 7, right). 8 not backed (no Arabidopsis member). Group C: 0 of 10 (no member of the species in any cluster: 11 to 20). No reviewed enzyme at all for 4, 6, 17, 20 (no EC; 6 has an unreviewed protein).
Wrong by record: 3, 5, 10 (and 7 through the UGT clusters). Homology adds wrong enzymes, as job 405 found. Group A 7, C 0.

## Answer to the question
For group C (a record exists, organism has no KEGG gene by EC) no route backs even one step: KEGG organism map 0/10, Reactome 0/10, BioCyc cannot read, UniRef50 0/10. The C steps are mostly reactions of other species (tylosin, cephalosporin, DIBOA, nicotianamine, flavonol sulfates) or other pathways, so no backing is expected.
For group A only route 1 backs without a wrong step (4 right, 2 repeats of 6). It would need a repeat guard. Its value is the reaction lookup by EC or compound pair: 1 and 2 (hercynine) are found with a record. Not a species route for C.
Not run: a model call (none), BioCyc (blocked), InterPro entry types (any shared id counted).
Scripts: gather.py, route1.py (.json), route2.py (.json), route4.py (.json, .log), k_names.py, k_n6.py, k_sum4.py, k_test.py. Lines added and removed in t2pw_slim and tests: 0 and 0. No commit.
ERRORS row (text only, not written): species evidence routes counted on 20 dashed steps; KEGG organism map backs 6 of 10 group A, 0 of 10 group C; Reactome, BioCyc, UniRef50 do not qualify.
