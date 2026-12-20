# Job 34: is the output right? (report only)

Runs read: the last 32-row run, `slim/runs/set-<key>-20261219-17xxxx..18xxxx` (final28to32.out). Extras listed with the scorer's own rule (`tests/set/score.py`, replicated, same counts: shikimate 41, galactose 29, folate 22, cysteine 20). Sources: KEGG REST (reaction equations and `link/<org>/ec:` gene lists, fetched 2026-12-19, cached in `C:/t/slimfetch/j34/cache`), Rhea/Reactome/AraCyc ids as carried in each step's own `evidence`, and the paper quotes in the run. No code or pipeline was touched.

Verdict key: **right** = the correct reaction (matches or duplicates a gold step); **real-but-omitted** = a genuine step of this pathway in this organism that the gold does not list; **WRONG** = wrong reaction, wrong direction, wrong organism or not part of this pathway (a step that is real chemistry but belongs to another pathway, or whose substrate is not a metabolite of the organism, is counted WRONG); **awaiting ruling** = folate R02287 and cysteine R00220 (kept out of the wrong tally).

Judgement calls (so you can re-cut): "not part of this pathway" is my call by the pathway name; KEGG's own map membership is not taken as proof (map pulls put purine, serine and glycolysis steps into folate, cysteine and galactose). If you count every genuine reaction that touches the pathway's compounds as real-but-omitted, the wrong tally drops by up to 7 (galactose r33; cysteine r14, r15, r46, r48, r75, r81; folate r55 is the 8th), and by 6 more if you accept KEGG-listed hydrolases whose substrates Arabidopsis does not make (galactose r25, r27, r31, r32, r36, r42).

## 1. Summary per row

| row | extras checked | right | real-but-omitted | WRONG | awaiting ruling | found steps checked | found steps that are really right |
|---|---|---|---|---|---|---|---|
| shikimate | 41 | 1 | 5 | 35 | 0 | all 7 (gold steps 7/7; steps r1,r3,r4,r5,r6,r7,r57) | 7/7 |
| galactose | 29 | 2 | 8 | 19 | 0 | all 4 found gold steps (steps r1,r2,r3,r4,r21,r65) | 3/4 (UDP-Glc 4-epimerase is "found" only by GALT steps and a malformed r3, see section 5) |
| folate | 22 | 0 | 16 | 6 | 0 (R02287 is r27 and r52, scored found) | all 6 found gold steps (r12,r18,r26,r27,r32,r34,r36,r51,r52,r53) | 5/6 (10-formylTHF + Met-tRNA is a false positive; the N5-formyl-THF + Glu step is right via R03189 r32/r53; R02287 r27/r52 awaiting) |
| cysteine | 20 | 0 | 11 | 8 | 1 (r80, R00220) | all 7 found gold steps (r7,r18,r19,r29,r32,r33,r77,r78) | 6/7 solid, plus r33 (same enzyme as the gold step, other acceptor) questionable; r77 is an unrelated alanine transaminase that rides on a shared key |
| **four rows** | **112** | **3** | **40** | **68** | **1** | | |
| other 28 rows | | | | | | 53 (2 each; 1 each for phaseic, phytanic, sulfate) | 53/53 right in substance. 2 carry a wrong EC label (urea r17, sulfate r1), 1 a stray KEGG accession (catecholamine r7 shows tyrosinase R00731 for tyrosine hydroxylase), 1 has a class-level input (pterin r10) |

Of the 68 wrong steps: **46** are paper-stated steps from reviews or off-topic papers (C1/C2), 16 are database pulls by the KEGG map code (C3/C4), 2 come from the agent loop, 2 from `kegg_link.connect`, 2 are misread quotes. Only **4 are direction or stoichiometry errors** (shikimate r56, folate r17, folate r20, cysteine r20) plus the two awaiting-ruling items (same kind).

## 2. One line per checked step (extras; the four full rows)
### 2a. shikimate (Arabidopsis; 41 extras)
| row step | reaction | status | verdict | source | cause if wrong |
|---|---|---|---|---|---|
| shikimate r2 | pyranose DAHP -> 3-dehydroquinate | stated | right | duplicate of r57 (gold DAHP -> DHQ, KEGG R03083, EC 4.2.3.4, ath AT5G66120); "pyranose DAHP" is the paper name; scorer saw a name mismatch |  |
| shikimate r8 | chorismate -> prephenate | stated | real-but-omitted | KEGG R01715 chorismate mutase EC 5.4.99.5, ath AT1G69370, AT3G29200, AT5G10870; Rhea 13897 |  |
| shikimate r9 | chorismate -> anthranilate + H+ | stated | real-but-omitted | KEGG R00985 EC 4.1.3.27, ath 9 loci (AT5G05730 ASA1 etc.); step omits Gln/pyruvate/Glu |  |
| shikimate r10 | 3-dehydroquinate + NADPH + H+ -> quinate + NADP+ | stated | WRONG | quinate dehydrogenase EC 1.1.1.24/1.1.1.282: KEGG ath has 0 genes; the quote is about other plants. Step has ec=[] so no gene check ran | C1 (wrong organism, EC-less) |
| shikimate r12 | 3-dehydroshikimic acid -> 3-aminobenzoic acid | stated | WRONG | paper quote only; PctV, Streptomyces (3-aminobenzoate); no ath gene/EC (ec=[]) | C1 |
| shikimate r13 | 3-dehydroshikimic acid -> gallic acid | stated | WRONG | paper quote only; Juglans regia SDH (gallate); not Arabidopsis; no ath gene/EC (ec=[]) | C1 |
| shikimate r14 | shikimate + coenzyme A + ATP -> shikimate-CoA | stated | WRONG | paper quote only; AsuB1, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r15 | 1-cyclohexenylcarboxyl-CoA -> cyclohexanecarboxyl-CoA | stated | WRONG | paper quote only; ChcA, S. collinus; no ath gene/EC (ec=[]) | C1 |
| shikimate r16 | chorismate -> isochorismate | stated | real-but-omitted | KEGG R01717 EC 5.4.4.2, ath AT1G74710 (ICS1), AT1G18870, AT1G68890 |  |
| shikimate r17 | isochorismate -> 2,3-trans-CHD | stated | WRONG | paper quote only; EntB, E. coli (enterobactin); no ath gene/EC (ec=[]) | C1 |
| shikimate r18 | 2,3-trans-CHD -> 2,3-dihydroxybenzoic acid | stated | WRONG | paper quote only; EntA, E. coli; no ath gene/EC (ec=[]) | C1 |
| shikimate r19 | chorismate -> 3,4-trans-dihydroxycyclohexa-1,5-dienecarboxylic acid | stated | WRONG | paper quote only; FkbO, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r20 | chorismate -> 3-hydroxybenzoic acid | stated | WRONG | paper quote only; Hyg5/Bra8, Streptomyces (3-HBA); no ath gene/EC (ec=[]) | C1 |
| shikimate r21 | chorismate -> 4-hydroxybenzoic acid | stated | WRONG | paper quote only; UbiC, E. coli (4-HBA); no ath gene/EC (ec=[]) | C1 |
| shikimate r22 | chorismate + glutamine -> 4-amino-4-deoxychorismic acid + glutamate | stated | real-but-omitted | ADCS EC 2.6.1.85, ath AT2G28880; the quote names bacterial PabA/PabB but the step is real in Arabidopsis (folate branch) |  |
| shikimate r23 | 4-amino-4-deoxychorismic acid -> para-aminobenzoic acid + H+ | stated | real-but-omitted | ADC lyase EC 4.1.3.38, ath AT5G57850; pyruvate omitted |  |
| shikimate r24 | 4-amino-4-deoxychorismic acid -> 4-amino-4-deoxyprephenate | stated | WRONG | paper quote only; CmlD, S. venezuelae (chloramphenicol); no ath gene/EC (ec=[]) | C1 |
| shikimate r25 | chorismate -> 2-amino-2-deoxyisochorismic acid | stated | WRONG | paper quote only; SgcD, Streptomyces (enediyne); no ath gene/EC (ec=[]) | C1 |
| shikimate r26 | 2-amino-2-deoxyisochorismic acid -> 3-enolpyruvoylanthranilate | stated | WRONG | paper quote only; SgcG, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r27 | 3-enolpyruvoylanthranilate -> benzoxazinolate | stated | WRONG | paper quote only; XsbC, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r28 | 2-amino-2-deoxyisochorismic acid -> trans-2,3-dihydro-3-hydroxyanthranilic acid | stated | WRONG | paper quote only; DHHA route, bacterial phenazine/other; no ath gene/EC (ec=[]) | C1 |
| shikimate r29 | trans-2,3-dihydro-3-hydroxyanthranilic acid -> 6-amino-5-oxocyclohex-2-ene-1-carboxylic acid | stated | WRONG | paper quote only; PhzF, Pseudomonas (phenazine); no ath gene/EC (ec=[]) | C1 |
| shikimate r30 | prephenate -> endocyclic dihydro-4-hydroxyphenylpyruvate | stated | WRONG | paper quote only; SalX, Salinispora; scope wrongly core; no ath gene/EC (ec=[]) | C1 |
| shikimate r31 | endocyclic dihydro-4-hydroxyphenylpyruvate -> exocyclic H2HPP | stated | WRONG | paper quote only; bacilysin, Bacillus; no ath gene/EC (ec=[]) | C1 |
| shikimate r32 | tryptophan -> 3-hydroxyanthranilic acid | stated | WRONG | paper quote only; Trp -> 3-HAA lumped, quote is bacterial natural product; no ath gene/EC (ec=[]) | C1 |
| shikimate r35 | alkyl 5-hydroxylanthranilate -> diazo-AHA | stated | WRONG | paper quote only; alkyl 5-hydroxylanthranilate, tasikamide, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r36 | diazo-AHA + peptidic aldehyde core -> tasikamides | stated | WRONG | paper quote only; tasikamide, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r37 | anthranilate -> methylated anthranilate | stated | WRONG | paper quote only; anthranilate N-methyltransferase, Ruta graveolens; not Arabidopsis; no ath gene/EC (ec=[]) | C1 |
| shikimate r38 | hydroxylated anthranilates + CoA-activated cinnamates -> avenanthramides | stated | WRONG | paper quote only; HHT avenanthramide, oat; no ath gene/EC (ec=[]) | C1 |
| shikimate r39 | phosphoenolpyruvate + iminoE4P -> aminoDAHP | stated | WRONG | paper quote only; RifH aminoDAHP, Amycolatopsis; scope wrongly core; no ath gene/EC (ec=[]) | C1 |
| shikimate r40 | aminoDAHP -> aminoDHQ | stated | WRONG | paper quote only; RifG/aminoDHQ, Amycolatopsis; scope core; no ath gene/EC (ec=[]) | C1 |
| shikimate r41 | aminoDHQ -> aminoDHS | stated | WRONG | paper quote only; RifJ, Amycolatopsis; scope core; no ath gene/EC (ec=[]) | C1 |
| shikimate r42 | aminoDHS -> aminoshikimate | stated | WRONG | paper quote only; RifI, Amycolatopsis; scope core; no ath gene/EC (ec=[]) | C1 |
| shikimate r43 | aminoDHS -> 3,5-AHBA | stated | WRONG | paper quote only; RifK AHBA synthase, Amycolatopsis; scope core; no ath gene/EC (ec=[]) | C1 |
| shikimate r44 | 16-demethyl salinisporamycin -> 16-demethylsaliniketal | stated | WRONG | paper quote only; salinisporamycin, Salinispora; no ath gene/EC (ec=[]) | C1 |
| shikimate r45 | 3,5-AHBA -> 3,5-AHBA-MmcB adduct | stated | WRONG | paper quote only; MitE, Streptomyces (mitomycin); no ath gene/EC (ec=[]) | C1 |
| shikimate r46 | UDP-N-acetylglucosamine + 3,5-AHBA-MmcB adduct -> glycosylated 3,5-AHBA intermediate | stated | WRONG | paper quote only; MitB, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r47 | glycosylated 3,5-AHBA intermediate -> 170 | stated | WRONG | paper quote only; MitC, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r48 | imine form of 171 -> amine 172 | stated | WRONG | paper quote only; MitF, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r49 | amine 172 -> diastereomeric epoxides | stated | WRONG | paper quote only; MitD, Streptomyces; no ath gene/EC (ec=[]) | C1 |
| shikimate r56 | shikimate + NADP+ -> 3-dehydroshikimic acid + NADPH + H+ | filled | WRONG | KEGG R02413 (EC 1.1.1.25, ath AT3G06350) is real, but this runs shikimate -> 3-dehydroshikimate, opposite to the stated r4 (DHS -> shikimate); a reverse duplicate | C6 agent loop fill in KEGG direction |

### 2b. galactose (Arabidopsis; 29 extras)
| row step | reaction | status | verdict | source | cause if wrong |
|---|---|---|---|---|---|
| galactose r5 | raffinose -> galactose + sucrose | stated | real-but-omitted | quote PMID 36762861 (Arabidopsis AtAkaGal3); KEGG R01103 EC 3.2.1.22, ath 3 genes |  |
| galactose r6 | raffinose -> stachyose + sucrose | stated | real-but-omitted | same paper: raffinose + raffinose -> stachyose + sucrose (donor and acceptor both raffinose); step shows one raffinose; ath AGAL, 3.2.1.22 |  |
| galactose r7 | D-GlcA -> GlcA-1-phosphate | stated | WRONG | paper PMID 25686901 is an in-vitro multienzyme synthesis of UDP-uronic acids; AtGlcAK is a real Arabidopsis enzyme but glucuronate is not on galactose degradation | C1+C2 name-search paper |
| galactose r8 | D-GalA -> GalA-1-phosphate | stated | WRONG | Bifidobacterium infantis galactokinase on GalA (in vitro); wrong organism, ec=[] | C1+C2 |
| galactose r9 | D-ManA -> ManA-1-P | stated | WRONG | in-vitro AtGlcAK activity on ManA, not a pathway step | C1+C2 |
| galactose r10 | GlcA-1-phosphate -> UDP-GlcA | stated | WRONG | BLUSP (B. longum) in a one-pot synthesis; not galactose degradation | C1+C2 |
| galactose r11 | GalA-1-phosphate -> UDP-GalA | stated | WRONG | AtUSP on GalA-1-P, in vitro substrate scope | C1+C2 |
| galactose r12 | ManA-1-P -> UDP-ManA | stated | WRONG | AtUSP on ManA-1-P, in vitro substrate scope | C1+C2 |
| galactose r13 | UDP-glucose -> UDP-GlcA | stated | WRONG | UDP-Glc dehydrogenase: generic statement in the paper intro; UDP-GlcA synthesis, not galactose degradation | C1+C2 |
| galactose r14 | UDP-GlcA -> UDP-GalA | stated | WRONG | tritium-labelled UDP-GalA made in vitro (historic note) | C1+C2 |
| galactose r15 | GDP-mannose -> GDP-ManA | stated | WRONG | GDP-mannose dehydrogenase, brown alga Ectocarpus; wrong organism | C1+C2 |
| galactose r16 | D-ManA -> L-GulA | stated | WRONG | alginate C5-epimerase, bacterial/algal polymer level; wrong organism | C1+C2 |
| galactose r17 | D-GlcA -> L-IdoA | stated | WRONG | heparan sulfate C5-epimerase (animal), polymer level; wrong organism | C1+C2 |
| galactose r18 | disaccharide (14) + UDP-GlcA -> heparosan trisaccharide (15) | stated | WRONG | Pasteurella multocida heparosan synthase PmHS2; wrong organism | C1+C2 |
| galactose r19 | D-Galactose -> alpha-D-Galactose | filled | right | KEGG R10619 EC 5.3.3 galactose mutarotase 5.1.3.3, ath 4 genes (AT3G01260 ...); same reaction as r65 (gold beta-D-Gal -> D-Gal, AraCyc), anthomer named generically |  |
| galactose r22 | D-Glucose 1-phosphate + UTP -> UDP-glucose + pyrophosphate | filled | real-but-omitted | KEGG R00289 UGP EC 2.7.7.9, ath 3 genes; regenerates UDP-Glc for the Leloir cycle |  |
| galactose r24 | D-Glucose 1-phosphate -> alpha-D-Glucose 6-phosphate | filled | right | KEGG R00959 PGM EC 5.4.2.2, ath 3 genes; this IS gold step 5 (Glc1P -> Glc6P); scorer missed it on "alpha-D-glucose 6-phosphate" (misses_final: id_mismatch) |  |
| galactose r25 | Melibiose + H2O -> D-Galactose + D-Glucose | filled | WRONG | KEGG R01101 melibiose + H2O: EC 3.2.1.22 has 3 ath genes but melibiose is not an Arabidopsis metabolite | C3 map on_route (galactose-releasing hydrolases) |
| galactose r26 | raffinose + H2O -> D-Galactose + sucrose | filled | real-but-omitted | KEGG R01103 raffinose hydrolysis, EC 3.2.1.22, ath 3 genes; raffinose is an Arabidopsis RFO |  |
| galactose r27 | 3-beta-D-Galactosyl-sn-glycerol + H2O -> D-Galactose + Glycerol | filled | WRONG | KEGG R01104 3-beta-galactosyl-sn-glycerol: substrate not an Arabidopsis metabolite (EC gene exists) | C3 |
| galactose r28 | Galactan + H2O -> D-Galactose + Galactan | filled | real-but-omitted | KEGG R01105 galactan, EC 3.2.1.23, ath 2 genes (BGAL); cell-wall galactan |  |
| galactose r29 | UDP-galactose + myo-Inositol -> alpha-D-Galactosyl-(1->3)-1D-myo-inositol + UDP + H+ | filled | real-but-omitted | KEGG R01192 galactinol synthase EC 2.4.1.123, ath 8 genes |  |
| galactose r30 | alpha-D-Galactosyl-(1->3)-1D-myo-inositol + H2O -> myo-Inositol + D-Galactose | filled | real-but-omitted | KEGG R01194 galactinol hydrolysis, EC 3.2.1.22, ath 3 genes |  |
| galactose r31 | Epimelibiose + H2O -> D-Mannose + D-Galactose | filled | WRONG | KEGG R01329 epimelibiose: not an Arabidopsis metabolite | C3 |
| galactose r32 | Lactose + H2O -> alpha-D-Glucose + D-Galactose | filled | WRONG | KEGG R01678 lactose: not an Arabidopsis metabolite (EC 3.2.1.23 has 2 ath genes, 3.2.1.108 none) | C3 |
| galactose r33 | alpha-D-Glucose + ATP -> alpha-D-Glucose 6-phosphate + ADP | filled | WRONG | KEGG R01786 hexokinase glucose + ATP -> Glc6P (EC 2.7.1.1, ath 6 genes): real, but glycolysis entry, not galactose degradation | C4 map grow (weak_direction) |
| galactose r36 | Melibiitol + H2O -> D-Sorbitol + D-Galactose | filled | WRONG | KEGG R02926 melibiitol: not an Arabidopsis metabolite | C3 |
| galactose r40 | stachyose + H2O -> raffinose + D-Galactose | filled | real-but-omitted | KEGG R03634 stachyose -> raffinose + Gal, EC 3.2.1.22, ath 3 genes |  |
| galactose r42 | D-Gal alpha 1->6D-Gal alpha 1->6D-Glucose + H2O -> D-Galactose + Melibiose | filled | WRONG | KEGG R05549 Gal-a1,6-Gal-a1,6-Glc: unusual trisaccharide, not an Arabidopsis metabolite | C3 |

### 2c. folate (human; 22 extras)
| row step | reaction | status | verdict | source | cause if wrong |
|---|---|---|---|---|---|
| folate r1 | methionine + ATP -> S-adenosylmethionine | stated | real-but-omitted | MAT EC 2.5.1.6, hsa 27430, 4143, 4144 (methionine cycle; not in PathBank folate pathway) |  |
| folate r2 | S-adenosylmethionine -> S-adenosylhomocysteine | stated | WRONG | generic "SAM -> SAH" from the sentence "each of these reactions produces AdoHcy"; no methyl acceptor, not a reaction any DB lists | C5 stated quote taken too generally |
| folate r3 | S-adenosylhomocysteine + H2O -> adenosine + homocysteine | stated | real-but-omitted | KEGG R00192 EC 3.13.2.1, hsa 3 genes (AHCY) |  |
| folate r4 | homocysteine + 5-methyltetrahydrofolate -> methionine + THF | stated | real-but-omitted | KEGG R00946 MTR EC 2.1.1.13, hsa 4548 |  |
| folate r5 | Cbl(II)MTR + S-adenosylmethionine -> Cbl(I)MTR | stated | real-but-omitted | quote: MTRR reactivates Cbl(II)MTR by reductive methylation with AdoMet; product written Cbl(I), SAH omitted; not a KEGG reaction |  |
| folate r6 | homocysteine + serine -> cystathionine | stated | real-but-omitted | KEGG R01290 CBS EC 4.2.1.22, hsa 875 |  |
| folate r7 | cystathionine -> cysteine + α-ketobutyrate | stated | real-but-omitted | KEGG R01001 CTH EC 4.4.1.1, hsa 1491; NH3 omitted |  |
| folate r8 | THF + serine -> 5,10-methyleneTHF | stated | real-but-omitted | SHMT in the paper; as written omits glycine (KEGG R00945 is the reverse direction); hsa 6470, 6472 |  |
| folate r9 | THF -> 5,10-methyleneTHF | stated | real-but-omitted | lump of 3 steps (THF -> 10-formylTHF -> methenylTHF -> methyleneTHF) named in the paper; gold lists the pieces |  |
| folate r10 | dUMP + 5,10-methylenetetrahydrofolate -> dTMP + dihydrofolate | stated | real-but-omitted | KEGG R02101 TYMS EC 2.1.1.45, hsa 7298 |  |
| folate r11 | dihydrofolate -> THF | stated | real-but-omitted | KEGG R00936/R00939 DHFR EC 1.5.1.3, hsa 1719; direction taken from the paper (KEGG writes THF -> DHF) |  |
| folate r13 | polyglutamates -> monoglutamates | stated | real-but-omitted | FOLH1/GCPII per the quote; class-level polyglutamate -> monoglutamate |  |
| folate r15 | Glycine + S-adenosylmethionine -> Sarcosine + S-adenosylhomocysteine + H+ | filled | real-but-omitted | KEGG R00367 GNMT EC 2.1.1.20, hsa 2 genes; in map00670 |  |
| folate r16 | Sarcosine + THF + Electron-transferring flavoprotein -> Glycine + 5,10-methylenetetrahydrofolate + Reduced electron-transferring flavoprotein | filled | real-but-omitted | KEGG R00611 SARDH EC 1.5.8.3, hsa 1 gene; in map00670 |  |
| folate r17 | THF + NAD+ -> Folate + NADH + H+ | filled | WRONG | KEGG R00937/R00940 is THF + 2 NAD(P)+ -> folate + 2 NAD(P)H, written folate-making; run drops the 2x coefficients and the physiological direction is folate -> DHF -> THF | C3 map on_route (target = "folate", picks reactions that MAKE it) |
| folate r20 | 5,10-methylenetetrahydrofolate + Glycine + H2O -> THF + serine | filled | WRONG | KEGG R00945 SHMT written methyleneTHF + Gly -> THF + Ser; the paper states the reverse (r8, THF + Ser -> methyleneTHF); both in the pathway, contradicting | C3 on_route direction; reverse_of guard missed r8 (no Gly in r8) |
| folate r30 | Betaine aldehyde + NAD+ + H2O -> Betaine + NADH + H+ | filled | real-but-omitted | KEGG R02565/R02566 EC 1.2.1.8, hsa 1 gene; in map00670 |  |
| folate r31 | Betaine + homocysteine -> N,N-Dimethylglycine + methionine | filled | real-but-omitted | KEGG R02821 BHMT EC 2.1.1.5, hsa 1 gene; Hcy remethylation alternative named in the paper |  |
| folate r35 | 5'-Phosphoribosylglycinamide + 5,10-Methenyltetrahydrofolate + H2O -> 5'-Phosphoribosyl-N-formylglycinamide + THF | filled | WRONG | KEGG R04326 uses 5,10-methenylTHF; GART uses 10-formylTHF (R04325 = r34); duplicate of r34 with a non-physiological donor | C3 on_route (both variants taken) |
| folate r37 | S-Methyl-L-methionine + homocysteine -> methionine | filled | WRONG | KEGG R11063 S-methylmethionine: dietary plant compound; EC 2.1.1.10 has 1 hsa gene (BHMT2) but not an endogenous human step | C4 map grow |
| folate r54 | 5,10-methylene-5,6,7,8-tetrahydrofolate + NAD+ -> 5,10-Methenyltetrahydrofolate + NADH | filled | real-but-omitted | Rhea 22892; MTHFD2 EC 1.5.1.15, hsa 2 genes; reverse of gold step 5,10-methenylTHF + NADH -> methyleneTHF, KEGG R01218 |  |
| folate r55 | dCMP + H2O + H+ -> dUMP + Ammonia | filled | WRONG | KEGG R01663 DCTD EC 3.5.4.12 is real, but nucleotide metabolism; dCMP entered the pathway only through the POSSIBLE step r44 | C7 kegg_link.connect counts compounds from possible steps as "already has" |

### 2d. cysteine (human; 20 extras)
| row step | reaction | status | verdict | source | cause if wrong |
|---|---|---|---|---|---|
| cysteine r1 | cystathionine -> cysteine | stated | real-but-omitted | KEGG R01001 CTH EC 4.4.1.1, hsa 1491; duplicate of r22 (short form not merged) |  |
| cysteine r2 | homocysteine + serine -> cystathionine | stated | real-but-omitted | KEGG R01290 CBS EC 4.2.1.22, hsa 875 |  |
| cysteine r3 | cystine -> cysteine | stated | real-but-omitted | quote: cystine reduced by GSH/thioredoxin; non-specific |  |
| cysteine r4 | glutathione + H2O -> cysteinylglycine + glutamate | stated | real-but-omitted | GGT, Rhea 28807, UniProt P36269 |  |
| cysteine r5 | cysteinylglycine + H2O -> cysteine + glycine | stated | real-but-omitted | CysGly dipeptidase, Rhea 28783 |  |
| cysteine r6 | cysteine -> cystine | stated | real-but-omitted | quote: cysteine readily oxidised to cystine; spontaneous/extracellular, inverse of r3 |  |
| cysteine r8 | sulfite + Oxygen + H2O -> sulfate | stated | real-but-omitted | SUOX, Rhea 24600 (H2O2 omitted in the run) |  |
| cysteine r9 | cystine + sulfite -> S-sulfocysteine | stated | real-but-omitted | quote: cystine scavenges sulfite to S-sulfocysteine (nonenzymatic); cysteine product omitted |  |
| cysteine r10 | hydrogen sulfide -> H2S catabolism | stated | WRONG | "hydrogen sulfide -> H2S catabolism": the product is a process name, not a compound; quote only says ETHE1 functions in H2S catabolism | C5 stated quote misread (process word became a compound) |
| cysteine r14 | glycine + S-Adenosyl-L-methionine -> Sarcosine + S-Adenosyl-L-homocysteine + H+ | filled | WRONG | KEGG R00367 GNMT: real in hsa but sarcosine/glycine methylation is not cysteine metabolism | C4 map grow (weak_direction) |
| cysteine r15 | serine -> Dehydroalanine + H2O | filled | WRONG | KEGG R00590 serine -> dehydroalanine (EC 4.3.1.17, hsa 2): serine catabolism, not cysteine | C4 |
| cysteine r20 | cysteine + glutathione + NADP+ -> S-Glutathionyl-L-cysteine + NADPH | filled | WRONG | KEGG R00900 written cysteine + GSH + NADP+ -> mixed disulfide + NADPH; physiology is the reverse (NADPH reduces the disulfide) | C4 (KEGG written direction kept) |
| cysteine r22 | cystathionine + H2O -> cysteine + 2-Oxobutanoate + Ammonia | filled | real-but-omitted | KEGG R01001 CTH EC 4.4.1.1; duplicate of r1 |  |
| cysteine r27 | cystine + H2O -> Pyruvate + Thiocysteine + Ammonia | filled | real-but-omitted | KEGG R02408 EC 4.4.1.1 (hsa 1) / 4.4.1.13 (hsa 2): cystine lyase activity; minor |  |
| cysteine r46 | L-Alanine + 2-Oxobutanoate -> Pyruvate + (S)-2-Aminobutanoate | filled | WRONG | KEGG R10992 EC 2.6.1.44 (hsa 2): ophthalmate branch, not cysteine | C4 |
| cysteine r48 | gamma-L-Glutamyl-L-2-aminobutyrate + glycine + ATP -> Ophthalmate + ADP + Orthophosphate | filled | WRONG | KEGG R10994 EC 6.3.2.3 (hsa 1): ophthalmate synthesis, not cysteine | C4 |
| cysteine r75 | O-Phospho-L-serine + H2O -> serine + Orthophosphate | filled | WRONG | KEGG R00582 PSPH (hsa 1): serine synthesis, upstream of the pathway | C6 agent loop fill (search loop) |
| cysteine r76 | ATP + gamma-L-Glutamyl-L-cysteine + glycine -> ADP + Orthophosphate + glutathione + H+ | filled | real-but-omitted | KEGG R00497 GSS EC 6.3.2.3, hsa 1; glutathione synthesis, cysteine fate |  |
| cysteine r80 | Pyruvate + Ammonia -> serine | filled | awaiting ruling | KEGG R00220 written serine -> pyruvate + NH3; the run has pyruvate + NH3 -> serine (reversed); PO ruling pending |  |
| cysteine r81 | glycine + 5,10-Methylenetetrahydrofolate + H2O -> serine + Tetrahydrofolate | filled | WRONG | KEGG R00945 SHMT (hsa 2): serine supply; KEGG direction methyleneTHF + Gly -> THF + Ser | C7 kegg_link.connect ("joins glycine and serine") through compounds of chained map steps |

## 3. Spot check of found steps on the other 28 rows (53 steps: 2 each, 1 each for phaseic, phytanic, sulfate which have one found step)
| row step | reaction | status | verdict | source | cause if wrong |
|---|---|---|---|---|---|
| caffeine r11 | 1-methylxanthine (1X) + H2O + Oxygen -> 1-methyluric acid (1U) + Hydrogen peroxide | filled | right | KEGG R07942 EC 1.17.3.2 (xanthine oxidase), hsa 1 gene |  |
| caffeine r13 | theobromine + H2O + Oxygen -> 3,7-Dimethyluric acid + Hydrogen peroxide | filled | right | KEGG R07978 EC 1.17.3.2, hsa 1 gene |  |
| spermidine r3 | putrescine + dcAdoMet -> spermidine + H+ | stated | right | Rhea 12721 (spermidine synthase); stated, no EC given |  |
| spermidine r4 | spermidine + dcAdoMet -> spermine + H+ | stated | right | Rhea 19973 (spermine synthase); stated |  |
| aba r15 | xanthoxin + NAD+ -> Abscisic aldehyde + NADH + H+ | filled | right | KEGG R06954 EC 1.1.1.288 (ABA2), ath 1 gene (AT1G52340); UniProt Q9C826 |  |
| aba r16 | 9'-cis-neoxanthin + phys-ent-participant85083 -> xanthoxin + C25-allenic-apo-aldehyde | filled | right | Plant Reactome R-ATH-1119765 + AraCyc; EC 1.13.11.51 NCED, ath 6 genes |  |
| catecholamine r7 | L-tyrosine + Oxygen + tetrahydrobiopterin -> L-3,4-dihydroxyphenylalanine + H2O + 4aOH-BH4 | filled | right | Rhea 18201 tyrosine hydroxylase (EC 1.14.16.2, hsa 1). The attached KEGG R00731 is the tyrosinase reaction (EC 1.14.18.1), a stray accession |  |
| catecholamine r11 | L-ascorbic acid + Oxygen + dopamine -> L-dehydroascorbate + norepinephrine + H2O | filled | right | Reactome R-HSA-209891 (DBH) |  |
| carotenoid r6 | GGPP -> Prephytoene diphosphate + Diphosphate | filled | right | KEGG R02065 EC 2.5.1.32 (PSY), ath 1 gene; Plant Reactome R-ATH-1119823 |  |
| carotenoid r15 | Zeaxanthin + Reduced ferredoxin + H+ + Oxygen -> Antheraxanthin + Oxidized ferredoxin + H2O | filled | right | KEGG R06946 EC 1.14.15.21 (ZEP), ath 1 gene |  |
| carnitine r18 | dioxygen + 2-oxoglutarate(2-) + trimethyllysine -> HTMLYS + succinate + carbon dioxide | filled | right | Reactome R-HSA-71241 (TMLHE), Rhea 14181 |  |
| carnitine r20 | TEABL + water + NAD(1-) -> hydron + deoxycarnitine + NADH(2-) | filled | right | Reactome R-HSA-71260 (ALDH9A1 TEABL -> deoxycarnitine) |  |
| taurine r2 | L-Cysteine + Oxygen -> 3-Sulfino-L-alanine + H+ | filled | right | KEGG R00893 EC 1.13.11.20 (CDO1), hsa 1 |  |
| taurine r6 | 3-Sulfino-L-alanine + H+ -> Hypotaurine + CO2 | filled | right | KEGG R02466 EC 4.1.1.15/4.1.1.29 (CSAD), hsa 2 each |  |
| histamine r10 | 4-Imidazolone-5-propanoate + H2O -> N-Formimino-L-glutamate | filled | right | KEGG R02288 EC 3.5.2.7 (AMDHD1), hsa 1 |  |
| histamine r19 | histamine + Oxygen + H2O -> Imidazole-4-acetaldehyde + Hydrogen peroxide + Ammonia | filled | right | KEGG R02150 EC 1.4.3.22 (AOC1), hsa 1 |  |
| creatine r4 | guanidinoacetate + S-Adenosyl-L-methionine -> Creatine + S-Adenosyl-L-homocysteine + H+ | filled | right | KEGG R01883 EC 2.1.1.2 (GAMT), hsa 1 |  |
| creatine r5 | Creatine + ATP -> Phosphocreatine + ADP + H+ | filled | right | KEGG R01881 EC 2.7.3.2 (CKB/CKM...), hsa 5 |  |
| urea r14 | l-citrulline + aspartate + ATP -> N-(L-Arginino)succinate + AMP + Diphosphate | filled | right | KEGG R01954 EC 6.3.4.5 (ASS1), hsa 1; Reactome R-HSA-70577 |  |
| urea r17 | carbamoylphosphate + l-ornithine -> l-citrulline + hydrogenphosphate + hydron | filled | right (EC label wrong) | Reactome R-HSA-70560 (OTC) is right; the protein carries EC 2.1.2.1 (that is SHMT, OTC is 2.1.3.3): wrong EC annotation. Also an unrelated ARG1 Reactome note is attached as evidence |  |
| heme r18 | heme b + [Reduced NADPH---hemoprotein reductase] + oxygen -> Biliverdin + CO + [Oxidized NADPH---hemoprotein reductase] + Fe2+ + H2O + H+ | filled | right | KEGG R00311 EC 1.14.14.18 (HMOX), hsa 2 |  |
| heme r33 | heme b + trans,trans-Farnesyl diphosphate + H2O -> heme o + Diphosphate | filled | right | KEGG R07411 EC 2.5.1.141 (COX10), hsa 1 |  |
| glutathione r29 | insulin + GSH -> Reduced insulin + GSSG | filled | right | KEGG R02824 EC 1.8.4.2, hsa 1; real protein-disulfide reduction, generic substrate (insulin) |  |
| glutathione r42 | GSH + ROOH -> GSSG + ROH + H2O | filled | right | KEGG R12578 EC 1.11.1.27 (GPX), hsa 1 |  |
| b6 r10 | pyridoxamine + H2O + Oxygen -> pyridoxal + Hydrogen peroxide + Ammonia | filled | right | KEGG R01710 EC 1.4.3.5, hsa 1 (PNPO acts on PMP; free pyridoxamine is KEGG-listed, minor) |  |
| b6 r42 | pyridoxal 5'-phosphate + H2O -> pyridoxal + Orthophosphate | filled | right | KEGG R00173 EC 3.1.3.74 (PDXP), hsa 2 |  |
| omega3 r2 | LA -> GLA | stated | right | FADS2 delta-6 desaturase (UniProt O95864); stated, matches gold LA -> GLA |  |
| omega3 r9 | DGLA -> ARA | stated | right | FADS1 delta-5 desaturase; stated, DGLA -> ARA |  |
| choline r4 | L-serine + H+ -> ethanolamine + CO2 | filled | right | AraCyc choline biosynthesis I/II, Rhea 45824 (serine decarboxylase); ec empty |  |
| choline r9 | phosphocholine + H2O -> choline + phosphate | filled | right | AraCyc EC 3.1.3.75, Rhea 10492. KEGG ath lists 0 genes for 3.1.3.75: DB-asserted step that an EC-gene gate would wrongly block |  |
| gibberellin r3 | ent-Kaurene + [Reduced NADPH---hemoprotein reductase] + Oxygen -> Kaur-16-en-18-ol + [Oxidized NADPH---hemoprotein reductase] + H2O | filled | right | KEGG R06291 EC 1.14.14.86 (KO), ath 1 gene |  |
| gibberellin r6 | Kaur-16-en-18-oic acid + [Reduced NADPH---hemoprotein reductase] + Oxygen -> ent-7alpha-Hydroxykaur-16-en-19-oic acid + [Oxidized NADPH---hemoprotein reductase] + H2O | filled | right | KEGG R06294 EC 1.14.14.107 (KAO), ath 2 genes |  |
| kdo r6 | D-Ribulose 5-phosphate -> D-arabinose-5-phosphate | filled | right | KEGG R01530 EC 5.3.1.13 (API), ath 1 gene |  |
| kdo r9 | 3-Deoxy-D-manno-octulosonate 8-phosphate + H2O -> 3-deoxy-alpha-D-manno-2-octulosonate + Orthophosphate | filled | right | AraCyc CMP-KDO biosynthesis II, EC 3.1.3.45; KEGG ath 0 genes: another DB-asserted step an EC-gene gate would block |  |
| plastoquinol r4 | 3-(4-hydroxyphenyl)pyruvate + dioxygen -> CO2 + homogentisate | filled | right | AraCyc plastoquinol-9 biosynthesis I, EC 1.13.11.27 (HPPD), ath 1 gene |  |
| plastoquinol r10 | L-Tyrosine + 2-Oxoglutarate -> 3-(4-hydroxyphenyl)pyruvate + L-Glutamate | filled | right | KEGG R00734 EC 2.6.1.1 (TAT), ath 6 genes |  |
| phaseic r1 | phys-ent-participant82641 + Oxygen + proton + NADPH -> 8'-hydroxyabscisate + NADP+ + water | filled | right | Plant Reactome R-ATH-1119866 (ABA 8'-hydroxylase, CYP707A), Rhea 12897. Only one found step in the row |  |
| pantothenate r9 | Pantetheine + H2O -> Pantothenate + Cysteamine | filled | right | KEGG R02973 EC 3.5.1.92 (VNN1/2), hsa 2 |  |
| pantothenate r13 | (R)-4'-Phosphopantothenoyl-L-cysteine -> Pantetheine 4'-phosphate + CO2 | filled | right | KEGG R03269 EC 4.1.1.36 (PPCDC), hsa 1 |  |
| ketone r16 | 3-hydroxy-3-methylglutaryl-CoA -> acetyl-CoA + Acac | filled | right | KEGG R01360 EC 4.1.3.4 (HMGCL), hsa 2; Reactome R-HSA-74180 |  |
| ketone r20 | ATP + CoA-SH + Acac -> diphosphate(3-) + acetoacetyl-CoA + adenosine 5'-monophosphate(2-) | filled | right | Reactome R-HSA-5694494 (AACS), Rhea 16117 |  |
| thiamine r54 | thiamine triphosphate + H2O -> hydrogenphosphate + ThDP + H+ | filled | right | Reactome R-HSA-965067 (THTPA), Rhea 11744 |  |
| thiamine r55 | ATP(4-) + thiamine -> ThDP + adenosine 5'-monophosphate(2-) + H+ | filled | right | Reactome R-HSA-196761 (TPK1), Rhea 11576 |  |
| phytanic r2 | phytanoyl-CoA + 2-Oxoglutarate + Oxygen -> 2-Hydroxyphytanoyl-CoA + Succinate + CO2 | filled | right | KEGG R05722 EC 1.14.11.18 (PHYH), hsa 1 |  |
| sulfate r1 | dioxygen + sulfite(2-) + water -> hydrogen peroxide + SO4(2-) | filled | right (EC label wrong) | Reactome R-HSA-1614544 (SUOX) is right; the protein carries EC 1.8.5.1 (wrong; SUOX is 1.8.3.1): wrong EC annotation |  |
| pterin r17 | GTP + H2O -> 7,8-Dihydroneopterin 3'-triphosphate + Formate | filled | right | KEGG R00424 EC 3.5.4.16 (GCH1), ath 1 gene |  |
| pterin r10 | pterins + para-amino benzoic acid -> dihydropteroate | stated | right (class-level input) | DHPS reaction; right in substance but the input is the class "pterins" rather than HMDHP-PP; stated from an abstract-only paper |  |
| farnesene r4 | Geranyl diphosphate + Isopentenyl diphosphate -> diphosphate + (2E,6E)-farnesyl diphosphate | filled | right | KEGG R02003 EC 2.5.1.10 (FPPS), ath 14 genes |  |
| farnesene r1 | (2E,6E)-farnesyl diphosphate -> (E,E)-alpha-farnesene + diphosphate | filled | right | AraCyc farnesene biosynthesis, EC 4.2.3.46, Rhea 27421; KEGG ath 0 genes (DB-asserted) |  |
| epoxysqualene r1 | squalene + reduced + dioxygen -> (3S)-2,3-epoxy-2,3-dihydrosqualene + oxidized + H2O + H+ | filled | right | AraCyc, EC 1.14.14.17 (SQE), ath 6 genes, Rhea 25282 |  |
| epoxysqualene r4 | Geranyl diphosphate + Isopentenyl diphosphate -> diphosphate + (2E,6E)-farnesyl diphosphate | filled | right | KEGG R02003 EC 2.5.1.10, ath 14 genes |  |
| phylloquinol r9 | Phytyl diphosphate + 2-Carboxy-1,4-naphthoquinone + H+ -> 2-Phytyl-1,4-naphthoquinone + Diphosphate + CO2 | filled | right | KEGG R12255 EC 2.5.1.130, ath 1 gene (AraCyc phylloquinol biosynthesis) |  |
| phylloquinol r12 | 1,4-Dihydroxy-2-naphthoate + oxidized electron carrier -> 2-Carboxy-1,4-naphthoquinone + reduced two electron carrier | filled | right | AraCyc RXN-17066 / KEGG R12254 (no EC); real per AraCyc |  |

## 4. Wrong steps grouped by cause in code (68)

Cause codes used in the tables: C1 to C7 below.

| code | cause | count | rows and steps | code path |
|---|---|---|---|---|
| C1 | **Paper-wide extraction, no organism or pathway filter.** A review or topic paper is read in full and every reaction in it becomes a solid `stated` step, many marked `scope=core`. All have `ec=[]`, so no gene check ever ran on them. | 46 | shikimate 34 (r10, r12-r15, r17-r21, r24-r32, r35-r49: Streptomyces, Amycolatopsis, E. coli, Salinispora, Ruta, oat, Juglans); galactose 12 (r7-r18) | stated steps enter through the extraction stage (`llm/` extraction, then `build/merge.py` `Merger.add_step`). The organism gate exists only in `lookup/kegg.py` (module steps, line ~263), `lookup/kegg_split.py` and `llm/agent_tools.py::organism_reason`. A paper quote bypasses all three. |
| C2 | **Name search picked an off-topic paper** (galactose only; no paper given). PMID 25686901 is a chemoenzymatic UDP-uronic-acid synthesis paper and supplied r7-r18. | (inside C1: 12) | galactose r7-r18 | `inputs/name_search.py` and `inputs/search.py` (`find_papers`, `judge`). The relevance judge passed it. |
| C3 | **KEGG map `on_route`**: reactions with the target among the products, in KEGG's written direction. Pulls hydrolases with substrates the organism does not make (galactose) and reactions that make "folate" itself. | 9 | galactose r25, r27, r31, r32, r36, r42 (EC has a gene, substrate does not exist in Arabidopsis); folate r17 (THF -> folate), r20 (SHMT backwards), r35 (R04326, non-physiological twin of R04325) | `lookup/kegg.py::_frame` with `lookup/kegg_map.py::on_route` (`onroute`, why-text "on a route to ..."). The `reverse_of` guard (`lookup/kegg_look.py`) did not fire for folate r20 because the stated r8 lacks glycine, so its compound set does not match. |
| C4 | **KEGG map `grow` (chained, `weak_direction`)**: a map reaction taken because one side touches a solid step, up to 2 hops, in KEGG's written direction. | 7 | galactose r33; folate r37; cysteine r14, r15, r20 (direction), r46, r48 | `lookup/kegg_map.py::grow` (DEPTH = 2); run ids listed in `pw.run["weak_direction"]` (folate r15, r16, r30, r31, r37; cysteine r14, r15, r18, r19, r20, r27, r29, r32, r33, r46, r48; galactose r24, r33). |
| C5 | **Stated quote misread or too generic** | 2 | folate r2 ("each of these reactions produces AdoHcy" became SAM -> SAH); cysteine r10 (the phrase "H2S catabolism" became a product compound) | extraction prompt/schema (`llm/schema.py` Step); `llm/second_look.py` did not reject them. |
| C6 | **Agent search loop filled a step** from a tool result without checking it against the pathway | 2 | shikimate r56 (R02413 written shikimate -> DHS; the paper's r4 is DHS -> shikimate, so a reverse duplicate); cysteine r75 (PSPH, serine synthesis) | `llm/agent.py` and `llm/agent_ground.py` ("found by the search loop"). `organism_reason` is checked, direction against existing steps is not. |
| C7 | **`kegg_link.connect`** joined two compounds that "the pathway already has" but one was brought in only by a possible or chained step | 2 | folate r55 (dCMP entered through the possible step r44); cysteine r81 (glycine from chained r14) | `lookup/kegg_link.py` (`_add`, why-text "joins X and Y, which the pathway already has"). |

### Wrong-organism flag for the parallel job that loosens database skips

* **None of the 68 wrong steps is a filled step whose EC has no gene in the organism.** All filled and map-pulled steps in the four rows passed a gene check (their notes list the `ath`/`hsa` loci, and I re-fetched `link/<org>/ec:` for every EC of the whole 32-row set).
* The wrong-organism steps are all **stated, EC-less**: shikimate 34 (above), galactose r8, r15, r16, r17, r18. No gene check can see them because they have no EC. Loosening the EC-gene skip does not admit them, but nothing else stops them either. If the skip is loosened for stated steps they will pass untouched.
* Across all 32 rows only **11 solid steps have an EC with zero genes** in the run organism (checked against KEGG `link/ath` or `link/hsa`): caffeine r2 (1.14.13.178, which I read as a bacterial methylxanthine demethylase EC; the step itself is the gold step), carnitine r21 (1.14.13.11, wrong EC), choline r9 (3.1.3.75), kdo r1 (4.1.2.16, a deleted EC), kdo r9 (3.1.3.45), thiamine r2 (1.2.1.105, KEGG lists the human 2-oxoglutarate dehydrogenase under another EC), sulfate r1 (1.8.5.1, wrong EC), sulfate r2 (2.4.1.154, a transferase EC on a sulfatase step), farnesene r1 (4.2.3.46), farnesene r2 (4.2.3.47), epoxysqualene r3 (2.5.1.103). **None of these is wrong.** Five of them (choline r9, kdo r9, farnesene r1, r2, epoxysqualene r3) are organism-specific database assertions (AraCyc) where KEGG's `ath` list is simply empty; six carry a wrong or retired EC label on a correct step. So a gene gate based on KEGG EC alone would block real steps; and a loosened gate must not be loosened for steps whose only source is a paper quote or a KEGG map pull.

### Other defects seen on the way (not counted as wrong steps)

* Duplicates not merged (`build/rejoin.py`): cysteine r1 / r22 (R01001), shikimate r2 / r57, galactose r19 / r65, folate r27 / r52 (R02287) and r32 / r53 (R03189; "Folinic acid" vs "5-formylTHF" style names), shikimate r4 / r56 (reverse pair).
* Wrong EC label on a correct step: urea r17 (OTC carries EC 2.1.2.1, SHMT's), sulfate r1 (1.8.5.1 for SUOX, correct 1.8.3.1), caffeine r2, carnitine r21, kdo r1, sulfate r2.
* Stray evidence accession: galactose r2 (GALT step carries KEGG R00291, the UDP-Glc epimerase; the right id is R00955), catecholamine r7 (tyrosinase R00731), urea r17 (an unrelated ARG1 Reactome note).
* Stoichiometry dropped from the KEGG equation: folate r17 (2 NAD(P)+ becomes 1).

## 5. Found steps that the scorer counts but are not what the gold step says (false positives)

The scorer needs one shared key on each side (`gin & rin and gout & rout`), so one shared common metabolite on each side is enough.

| row | gold step | counted found by | what the run step really is |
|---|---|---|---|
| galactose | UDP-glucose -> UDP-galactose (UGE, EC 5.1.3.2) | r2 and r21 (GALT: Gal-1-P + UDP-Glc -> Glc-1-P + UDP-Gal, real, KEGG R00955) and **r3** | r3 is `UDP-galactose + UDP-glucose -> UDP-galactose + UDP-glucose`, a malformed identity step (the quote "the equilibrium between UDP-Gal and UDP-Glc can then be adjusted..." read as a step). The row has no proper UGE step. So 4/5 is really 3/5. |
| galactose | Gal-1-P + UDP-Glc -> Glc-1-P + UDP-Gal (GALT) | also r4 | r4 is Gal-1-P + UTP -> UDP-Gal + PPi (UDP-sugar pyrophosphorylase, EC 2.7.7.64, ath 1 gene): real, but another enzyme (r21 is the GALT step) |
| folate | 10-formylTHF + Met-tRNA -> THF + fMet-tRNA (EC 2.1.2.9) | r18 (ALDH1L1), r34 (GART, R04325), r36 (AICART, R04560) | none is the tRNA formyltransferase; the step shares only 10-formylTHF in and THF out. 6/15 is really 5/15. |
| folate | N5-formylTHF + Glu -> THF + N-formyl-Glu | r32/r53 (R03189, right) and **r27/r52 (R02287, formimino, awaiting ruling)** | R02287 shares THF and glutamate only |
| cysteine | 3-mercaptopyruvate + cyanide -> pyruvate + thiocyanate | r33 (MPST, KEGG R03105, mercaptopyruvate + thioredoxin -> H2S + pyruvate) | same enzyme (EC 2.8.1.2, hsa 2 genes), different acceptor, so a different reaction; questionable |
| cysteine | Cys/sulfinoalanine + 2-OG -> product + Glu (two aminotransferase gold steps) | also r77 (alanine + 2-OG -> pyruvate + Glu, ALT, KEGG R00258) | unrelated transaminase; shares 2-OG and Glu. Hidden wrong step (not in the extras count). |
| folate | DHF + NADP -> folate + NADPH | r26 (R02235, `DHF + NAD+ -> folate + NADH`) | matches the gold step as PathBank wrote it, but the physiological direction is folate -> DHF -> THF and the cofactor is NADP; the same direction issue as extra r17 |

Reverse check, the scorer's misses that are really found: galactose r24 is gold step 5 (Glc-1-P -> Glc-6-P, KEGG R00959) and is scored extra only because the run says "alpha-D-glucose 6-phosphate" (already in misses_final as `id_mismatch`). Folate r54 is the reverse of a gold step (methenyl-THF + NADH -> methylene-THF).
