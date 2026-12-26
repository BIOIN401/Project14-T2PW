# Group p, rows p01 to p10

Labels are AI-made (one Claude model, one pass). They are not checked by a person.

Every row came out "same". In each row X and Y have the same reference steps solid and the same largest gap.

| Row | Reference | Chain | X gap | X solid/dashed/absent | X route | Y gap | Y solid/dashed/absent | Y route | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| p01 | WP4598 | 19 | 5 | 4/1/14 | partly | 5 | 4/1/14 | partly | same |
| p02 | WP2211 | 3 | 0 | 3/0/0 | right | 0 | 3/0/0 | right | same |
| p03 | WP1493 | 21 | 21 | 0/0/21 | none | 21 | 0/0/21 | none | same |
| p04 | WP3015 | 1 | 0 | 1/0/0 | right | 0 | 1/0/0 | right | same |
| p05 | WP2860 | 14 | 1 | 13/0/1 | right | 1 | 13/0/1 | right | same |
| p06 | WP2634 | 22 | 7 | 5/9/8 | partly | 7 | 5/9/8 | partly | same |
| p07 | WP4701 | 13 | 13 | 0/0/13 | none | 13 | 0/0/13 | none | same |
| p08 | WP2212 | 9 | 0 | 9/0/0 | right | 0 | 9/0/0 | right | same |
| p09 | WP2210 | 2 | 0 | 2/0/0 | right | 0 | 2/0/0 | right | same |
| p10 | WP1996 | 3 | 3 | 0/1/2 | none | 3 | 0/0/3 | none | same |

Pool labels, 68 steps: 39 right, 5 other-joined, 22 other-loose, 1 repeat, 1 wrong, 0 unclear.

Differences the rule does not count, but a reader may want:
- p06: X draws a solid step whose main compound is the same on both sides (wrong). Y has it dashed. Y is cleaner.
- p09: X has GGPP -> syn-CPP solid, and Y has it dashed. The reference shows it only as a link to another pathway. X is fuller.
- p10: X holds oleate -> linoleate, but only dashed. Y does not hold it. Y has two more solid palmitate steps, real but off this pathway.
- p05: X makes glyceraldehyde 3-phosphate with NADH in the solid step. The reference uses NADPH. Y says NAD(P)H.

How this was done, and its limits:
- All ten steps.md files were opened together at the start, not row by row. For each row the chain and the pool labels were still written before its X and Y were opened. The p10 GPML was printed in the same command that opened p09 X and Y.
- X and Y were judged from pathway.json. The only picture opened was p01 X.
- description.md is present on one side only: Y in p01, p02, p04, p06, p08; X in p05, p07, p09, p10; neither in p03. That can link sides across rows. It was not used, and no file said how a build was made.
- KEGG was not opened. KEGG-only steps were checked by class in ENZYME or by Rhea and UniProt.

## p01 Glucosinolates from aromatic amino acids, WP4598
Trp line: 1 Trp -> indole-3-acetaldoxime. 2 -> cysteine conjugate. 3 -> indolylmethylthiohydroximate. 4 -> desulfoglucosinolate. 5 -> glucobrassicin. 6 -> 4-hydroxy. 7 -> 4-methoxy. 8 glucobrassicin -> 1-hydroxy. 9 -> 1-methoxy.
Phe line: 10 Phe -> phenylacetaldoxime. 11 -> cysteine conjugate. 12 -> thiohydroximate. 13 -> desulfoglucotropeolin. 14 -> benzyl glucosinolate.
Tyr line: 15 Tyr -> oxime. 16 -> cysteine conjugate. 17 -> thiohydroximate. 18 -> desulfo form. 19 -> p-hydroxybenzyl glucosinolate.
The homophenylalanine line has unnamed compounds and is not counted.
- Pool: s5, s6, s9, s12 right (ENZYME 2.4.1.195, 1.14.14.156, 2.8.2.24; Rhea 52764). s1, s2, s3, s4, s7, s8, s10, s11 other-loose. They are the methionine-derived route (ENZYME 1.14.14.42, 1.14.14.43, 3.4.19.16, 2.8.2.38) and share no main compound with the Trp line.
- X and Y hold the same 20 reactions. Only enzyme names differ. 1, 2, 4, 5 solid. 3 (SUR1) dashed. 6 to 19 absent.
- Step 2 is drawn as a glutathione conjugate and then a glutamyl removal. That was taken as the same step in finer detail.
- Gap 5, counted inside the Phe or the Tyr line. Read as one list, it would be 14 in both.
- 12 of the 17 solid steps in each are the methionine route.

## p02 Geranylgeranyl diphosphate, WP2211
1 DMAPP + IPP -> GPP. 2 -> FPP. 3 -> GGPP.
- Pool: s2, s3, s4 right (Rhea 17653, 19361, 22408). s1 other-joined (Rhea 23284): it makes DMAPP and is not on the reference.
- s2 also names 3-phosphoshikimate 1-carboxyvinyltransferase as an enzyme. That is a shikimate enzyme (ENZYME 2.5.1.19). It is on both sides.
- Both 3 of 3 solid. X has two dashed repeats, Y one.

## p03 C4 carbon assimilation, WP1493
C4 part: 1 CO2 -> bicarbonate. 2 with PEP -> oxaloacetate. 3 -> malate. 4 malate -> pyruvate + CO2. 5 pyruvate -> PEP. 6 oxaloacetate -> aspartate. 7 aspartate -> oxaloacetate. 8 oxaloacetate -> PEP + CO2.
Calvin part: 9 RuBP + CO2 -> 3PGA. 10 -> BPG. 11 -> GAP. 12 -> DHAP. 13 -> FBP. 14 -> F6P. 15 F6P + GAP -> E4P + X5P. 16 -> SBP. 17 -> S7P. 18 S7P + GAP -> R5P + X5P. 19 X5P -> Ru5P. 20 R5P -> Ru5P. 21 -> RuBP.
- Pool empty. Both files hold no reactions and there is no picture. The gap is the whole chain.

## p04 UDP-L-arabinose, WP3015
1 UDP-xylose -> UDP-L-arabinose.
- Pool: s1 right (Rhea 11320, ENZYME 5.1.3.5). Both hold it solid and nothing else.

## p05 Calvin cycle, WP2860
1 carbonic acid -> CO2. 2 RuBP -> 3PGA. 3 -> BPG. 4 -> GAP. 5 -> DHAP. 6 -> FBP. 7 -> F6P. 8 F6P + GAP -> X5P + E4P. 9 -> SBP. 10 -> S7P. 11 S7P + GAP -> R5P + X5P. 12 R5P -> Ru5P. 13 X5P -> Ru5P. 14 -> RuBP.
- Pool right: s1 (Rhea 14657), s2 (27626), s4 (ENZYME 4.1.2.13), s5 (30167), s6 (14801), s7 (19365), s9 (10508), s10 (18585), s11 (17461).
- s3 other-joined: DAHP synthase, shikimate route, uses E4P (Rhea 14717). s8 and s12 other-loose: malic enzyme (12653) and aspartate transaminase (21824).
- Both: 2 to 14 solid, 1 absent.
- X step 4 is solid with NADH and EC 1.2.1.12. The chloroplast enzyme uses NADPH (UniProt P25856, ENZYME 1.2.1.13). The conversion is right, so it was counted as solid.
- Both add the same solid C4-type steps. Y also adds DAHP synthase, and places the C4-type steps in the stroma. X leaves their place open.

## p06 Brassinolide, WP2634
Start: 1 episterol -> 5-dehydroepisterol. 2 -> 24-methylenecholesterol. 3 -> campesterol. 4 -> campest-4-en-3beta-ol. 5 -> campest-4-en-3-one. 6 -> 5alpha-campestan-3-one. 7 -> campestanol.
Late C6: 8 -> 6-deoxocathasterone. 9 -> 6-deoxoteasterone. 10 -> 3-dehydro-6-deoxoteasterone. 11 -> 6-deoxotyphasterol. 12 -> 6-deoxocastasterone. 13 -> 6alpha-hydroxycastasterone. 14 -> castasterone. 15 -> brassinolide.
Early C6: 16 campestanol -> 6alpha-hydroxycampestanol. 17 -> 6-oxocampestanol. 18 -> cathasterone. 19 -> teasterone. 20 -> 3-dehydroteasterone. 21 -> typhasterol. 22 -> castasterone.
- Pool right: s1, s6, s9 (ENZYME 1.14.14.178, UniProt O64989), s2 (Rhea 69971), s3 and s5 (ENZYME 1.3.1.22), s4 (Rhea 70043), s7 (Rhea 69923), s8 and s11 (ENZYME 1.14.14.179). s1, s2, s5, s9 are the early C-22 branch, which the reference does not draw.
- s10 wrong: the same compound is on both sides. It looks like a broken copy of s5. s12 repeat: it is s8 and s11 in one (Rhea 70031).
- Both: 6, 8, 13, 14, 15 solid. 4, 5, 9, 10, 11, 12, 18, 19, 20 dashed. 1, 2, 3, 7, 16, 17, 21, 22 absent.
- Gap 7 is the early C6 line, 16 to 22. The next is 1 to 5.
- X has s10 solid. Y has it dashed, and has two solid repeats instead. The rule asks for a smaller gap or more reference steps, so the verdict is same.

## p07 Mint monoterpenes, WP4701
1 GPP -> limonene. 2 -> trans-isopiperitenol. 3 -> cis-isopulegone. 4 -> pulegone. 5 -> menthone. 6 -> menthol. 7 menthone -> neomenthol. 8 pulegone -> menthofuran. 9 pulegone -> isomenthone. 10 -> isomenthol. 11 isomenthone -> neoisomenthol. 12 limonene -> trans-carveol. 13 -> carvone.
- Pool: s1 other-joined (Rhea 22408). It makes the start compound and is not on the reference.
- Both hold only that step. None of the 13 is there.
- The WikiPathways page says itself that grape is the wrong species for this pathway.

## p08 Methylerythritol phosphate pathway, WP2212
1 pyruvate + GAP -> DXP. 2 -> MEP. 3 -> CDP-ME. 4 -> CDP-ME 2-phosphate. 5 -> cyclic diphosphate. 6 -> HMBPP. 7 HMBPP -> IPP. 8 HMBPP -> DMAPP. 9 IPP -> DMAPP.
- Pool: all right. s2, s3, s4, s6, s7, s9 by Rhea 12605, 13429, 23284, 13717, 18437, 23864. s1 and s8 by ENZYME 1.17.7.4, s5 by 1.17.7.1.
- s1, s5, s8 show older electron carriers (NAD(P)H, protein dithiol), as the reference does. ENZYME now gives ferredoxin.
- Both 9 of 9 solid. X has five dashed repeats, Y three. Some dashed repeats in X carry an EC number that does not fit, such as 1.1.1.183 for the HMBPP reductase.

## p09 Oryzalexin S, WP2210
1 syn-CPP -> stemar-13-ene. 2 -> oryzalexin S. The reference shows syn-CPP coming from a linked pathway, so its making was not counted. That was fixed before X and Y were opened.
- Pool: s2 right (Rhea 25552, PMID 8651702). s4 right, but it lumps at least two hydroxylations (PMID 37220540). s5 right (ENZYME 5.5.1.14).
- s1 other-joined: ent-CPP leads to other diterpenes (Rhea 14841, PMID 30005875). s3 other-joined: makes GGPP (Rhea 17653).
- Both 2 of 2 solid. Only X is solid all the way from GGPP. If that step were counted, X would win this row, 3 to 2.
- Both carry many dashed paper steps. Y has a doubtful one, 9beta-pimaradiene -> oryzalexin S. The abstract gives stemarene as the precursor.

## p10 Linoleate, WP1996
The reference names only 1 oleate -> oleoyl-CoA. The rest is a template with "Substrate" and "Product". The chain was completed from UniProt P46313 (FAD2) and ENZYME 1.14.19.22 and 2.3.1.23: 2 oleoyl-CoA -> oleoyl-PC. 3 oleoyl-PC -> linoleoyl-PC.
- Pool: all twelve other-loose. s1 to s4 and s6 to s11 are saturated fatty acid synthesis (ENZYME 4.2.1.59, 1.3.1.9, 2.3.1.41, 1.1.1.100). s12 is acetyl-CoA carboxylase (Rhea 11308). s5 activates palmitate (Rhea 15421). None holds oleate or linoleate.
- X: no reference step solid. The desaturation is there as dashed oleate -> linoleic acid, so step 3 was scored dashed. 1 and 2 absent.
- Y: nothing after palmitate. All three absent.
- Both stop at C16 with solid steps, so neither shows the pathway.
- Several solid synthesis steps in both are placed in the mitochondrion. The plant enoyl reductase is a chloroplast enzyme (UniProt Q9SLA8).
