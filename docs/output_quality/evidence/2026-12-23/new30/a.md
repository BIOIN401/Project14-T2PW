# Group a: ten rows, builds X and Y

All labels are AI-made. No person has checked them.

Cells: largest gap / solid / dashed / absent / main route. No reference step was drawn backwards in either build.

| Row | Reference | Chain | X | Y | Verdict |
|---|---|---|---|---|---|
| a01 | WP4348 | 11 | 3 / 4 / 1 / 6 / partly | 3 / 4 / 1 / 6 / partly | same |
| a02 | WP3114 | 14 | 11 / 1 / 0 / 13 / partly | 11 / 1 / 0 / 13 / partly | Y |
| a03 | WP3193 | 9 | 9 / 0 / 0 / 9 / none | 9 / 0 / 0 / 9 / none | same |
| a04 | WP1388 | 6 | 1 / 5 / 0 / 1 / right | 1 / 5 / 0 / 1 / right | same |
| a05 | WP3894 | 10 | 5 / 3 / 1 / 6 / partly | 5 / 3 / 1 / 6 / partly | same |
| a06 | WP3146 | 4 | 3 / 1 / 0 / 3 / partly | 2 / 2 / 0 / 2 / partly | Y |
| a07 | WP993 | 10 | 3 / 1 / 1 / 8 / partly | 3 / 1 / 1 / 8 / partly | same |
| a08 | WP3192 | 8 | 8 / 0 / 0 / 8 / none | 8 / 0 / 0 / 8 / none | same |
| a09 | WP3254 | 10 | 1 / 4 / 4 / 2 / right | 1 / 4 / 1 / 5 / right | same |
| a10 | WP3901 | 10 | 4 / 2 / 0 / 8 / partly | 5 / 1 / 0 / 9 / partly | mixed |

Totals: same 7, Y better 2 (a02, a06), X better 0, mixed 1 (a10).

## How I counted

- All ten WikiPathways GPML files could be read. Chains were written down before X and Y were opened.
- Most references branch. The gap is the longest run of missing steps that join end to end along one branch.
- The WikiPathways arrow is the reference. Rhea and UniProt were read for the pool steps, plus two Europe PMC abstracts for a09.
- KEGG was not requested. A KEGG id in a step was not opened. The step was checked by its equation and enzyme elsewhere.
- I read pathway.json for every build, and one description.md (a01 X). I did not look at the pictures.

## a01 Lipoxygenases, mouse, WP4348: same

Chain: 1 arachidonate > 5-HpETE. 2 5-HpETE > LTA4. 3 LTA4 > LTB4. 4 LTB4 > 20-hydroxy-LTB4. 5 LTA4 > LTC4. 6 LTC4 > LTD4. 7 LTD4 > LTE4.
8 arachidonate > 12-HpETE. 9 12-HpETE > 12-HETE. 10 arachidonate > 15-HpETE. 11 15-HpETE > 15-HETE. Smaller end branches (hepoxilins, lipoxins, eoxins) are left out.
- s1 right (Rhea 16869, mouse Alox15 P39654). s2 right (Rhea 10428, Alox12 P39655). s3 right (Rhea 22324, Lta4h P24527). s4 right (WP4348 arrow, Alox5 P48999).
- X and Y: solid 1, 3, 8, 10. Dashed 2. Gap is 5 to 7. The LTB4 piece hangs on a dashed step in both.

## a02 Cori cycle, cattle, WP3114: Y

Chain: 1 glucose > G6P. 2 G6P > F6P. 3 F6P > FBP. 4 FBP > GAP + DHAP. 5 DHAP > GAP. 6 GAP > 1,3-BPG. 7 1,3-BPG > 3PG. 8 3PG > 2PG. 9 2PG > PEP.
10 PEP > pyruvate. 11 pyruvate > lactate. 12 lactate > pyruvate (liver). 13 pyruvate > G6P (one lumped arrow). 14 G6P > glucose. Pentose and glycogen arrows are side branches.
- s1 right (Rhea 20844, PC Q29RK2). s2 right (Rhea 10388, PCK1 Q8HYZ4). Both lie inside the lumped arrow 13. s3 right (Rhea 23444, LDHA P19858), step 12.
- X: solid 12 only. Y: solid 12, plus the first two reactions inside 13. Step 13 is not finished, so it is counted absent in Y.
- Gap is 1 to 11 in both. Y is better only because it has two more right solid steps and no wrong one. By strict count of finished reference steps the two tie.

## a03 Vitamin B12, cattle, WP3193: same

Chain: 1 cobalamin > haptocorrin-bound. 2 > intrinsic-factor-bound. 3 > transcobalamin-bound. 4 cobalamin > cob(II)alamin. 5 cob(II) > cob(I)alamin.
6 > adenosylcobalamin. 7 > methylcobalamin. 8 homocysteine > methionine. 9 methylmalonyl-CoA > succinyl-CoA.
- The pool is empty. X and Y hold no reactions. The gap is the whole chain.

## a04 Glycogen, zebrafish, WP1388: same

Chain: 1 G1P > UDP-glucose. 2 UDP-glucose > longer glycogen. 3 branching. 4 glycogen > G1P. 5 debranching > glucose. 6 G1P > G6P.
- s1 right (Rhea 19889, ugp2a). s2 right (Rhea 23536, pgm1). s3 right (gbe1b, EC 2.4.1.18). s4 right (Rhea 18549, gys2 Q5RGX8). s5 right (Rhea 41732, pygl Q5RKM9).
- Name fault in s3, s4 and s5: glycogen is called amylose or starch. The chemistry is right. s4 shows amylose on both sides.
- X and Y: solid 1, 2, 3, 4, 6. Step 5 is absent. Both also carry a dashed ADP-glucose step, which is not in the reference.

## a05 Fructose in proximal tubules, rat, WP3894: same

Chain: 1 glucose > sorbitol. 2 sorbitol > fructose. 3 fructose > F1P. 4 F1P > glyceraldehyde + DHAP. 5 glyceraldehyde > GAP. 6 DHAP <> GAP.
7 GAP + DHAP > FBP. 8 FBP > F6P. 9 F6P > G6P. 10 G6P > glucose. Fructose > F6P by hexokinase is a side arrow.
- s1 right (Rhea 30851, Aldob P00884). s2 right (Rhea 13941, Tkfc Q4KLZ6). s3 right (Rhea 18145, Khk Q02974).
- X and Y: solid 3, 4, 5. Dashed 6. Gap is 6 to 10. The polyol start is absent in both.
- Small difference: X gives s2 the EC of glycerol kinase (2.7.1.30). Y gives the right one (2.7.1.28).

## a06 Peroxisomal oxidation of tetracosanoyl-CoA, cattle, WP3146: Y

Chain: 1 tetracosanoyl-CoA > 2E-enoyl-CoA. 2 > 3-hydroxyacyl-CoA. 3 > 3-ketoacyl-CoA. 4 > docosanoyl-CoA + acetyl-CoA.
- s1 right (Rhea 40319, ACOX1 Q3SZP5). s2 right in chemistry (HSD17B4 Q0IIL6 in the reference).
- s2 has two faults. Its product is a class name. Its record, Rhea 45812, is listed for the HACD dehydratases (EC 4.2.1.134). The exact record is Rhea 39199.
- If s2 were called wrong for its record, this row would turn from Y to X.
- X: solid 1, gap 2 to 4. Y: solid 1 and 2, gap 3 to 4.

## a07 Arylamines, cattle, WP993: same

Chain: 1 arylamine > N-acetylarylamine. 2 > N-hydroxy-N-acetylarylamine. 3 > O-acetyl form. 4 arylamine > N-hydroxyarylamine. 5 > O-acetyl form.
6 N-hydroxyarylamine > N,O-sulfate. 7 arylamine > sulfamate. 8 arylamine > N-glucuronide. 9 N-hydroxy-N-acetyl > N-hydroxyarylamine. 10 N-acetylarylamine > arylamine.
- s1 right. Aniline stands for the class (Rhea 16613, cattle NAT1 Q1JPA6).
- X and Y: solid 1. Dashed 5. Gap is 2, 9, then 5 or 6. X draws step 5 twice, dashed, the second time with a different EC.

## a08 Neurotransmitter release cycle, cattle, WP3192: same

This is a process, not one chemical chain. The arrows join anchors, so stages were read from the node names and arrow ends.
Stages: 1 choline + acetyl-CoA > acetylcholine. 2 glutamine > glutamate. 3 vesicle loading. 4 docking. 5 priming, fusion and release. 6 reuptake.
7 glutamate > glutamine. 8 amine breakdown by MAOA.
- The pool is empty. Neither build has a solid step, and no dashed step matches a stage. The gap is the whole chain.
- X has one dashed step, GTP hydrolysis by Rab3A. Y has the same, plus a toxin cleavage and a sphingomyelinase step, both dashed.

## a09 Lidocaine, cattle, WP3254: same

Chain: 1 lidocaine > MEGX. 2 MEGX > glycinexylidide. 3 glycinexylidide > 2,6-xylidine. 4 xylidine > 4-hydroxy form. 5 xylidine > 2-amino-3-methylbenzoate.
6 lidocaine > 3-hydroxylidocaine. 7 3-hydroxylidocaine > 3-hydroxy-MEGX. 8 MEGX > 3-hydroxy-MEGX. 9 MEGX > xylidine. 10 lidocaine > xylidine.
- s4 right (step 1). s3 right (step 6). s1 right (step 9). s5 right (step 10). s2 is a repeat of s4 with the cosubstrates missing.
- Cattle support: abstracts of PMID 34311064 and 26118443 report MEGX, 3-hydroxylidocaine and the xylidine in cattle, and MEGX going to the xylidine in cattle liver.
- X: solid 1, 6, 9, 10. Dashed 2, 3, 7, 8. Y: solid 1, 6, 9, 10. Dashed 7.
- Solid step 9 leads across 2 and 3, so the gap is 1 in both. X has three more reference steps, but only dashed. Y draws step 1 without cosubstrates.

## a10 Lipid droplets, rat, WP3901: mixed

Chain: 1 fatty acid > acyl-CoA. 2 glycerol > G3P. 3 DHAP <> G3P. 4 G3P > lysophosphatidate. 5 > phosphatidate. 6 > DAG. 7 DAG > TAG. 8 TAG > DAG.
9 cholesterol > cholesterol ester. 10 cholesterol ester > cholesterol.
- s10 right (step 8, UniProt P0C548). s7 right (step 7, Rhea 10868, Dgat1 Q9ERM3).
- s5, s6, s8, s9 and s11 are repeats of s10: isomers or one named fat of the same reaction.
- s1 wrong. It runs backwards. UniProt P0C548 gives the direction of Rhea 38379 as right to left, which is fat breakdown.
- s2 other-joined: the transacylase reaction of the same enzyme (P0C548), not in the reference. s3 and s4 are repeats of s2.
- s12 other-joined: DAG > monoacylglycerol, one step past the end of the reference. The enzyme named is doubtful, since P0C548 does not list this reaction.
- X: solid 7 and 8, gap 2, 4, 5, 6. It also has the wrong solid step s1 and seven repeats. Y: solid 8 only, gap 2, 4, 5, 6, 7, no wrong step.
- X has one more right reference step and a smaller gap. It also has one more wrong solid step. By the brief that is mixed.

## Signs of how a build was made

- No file states it. Two things differ between the folders: only one of the two has a description.md where a build exists, and enzyme names are styled differently.
- I did not use either to judge.
