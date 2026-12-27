# Job 268: labels of the dashed steps that job 266's rule adds

The labels are AI-made, by one reader, not checked by a person or a second reader. 30 rows, 48 added dashed steps.
Records used: UniProt, Rhea and Reactome over the web, KEGG only from the cache on disk, four web searches.

## Marks

| Mark | Result | Limits | Reading |
|---|---|---|---|
| M1 added steps right | 23 of 48 = 48% | go on 80%, no under 65% | **No** |
| M2 wrong or of another pathway | 14 + 7 = 21 of 48 = 44% | go on 10%, no over 20% | **No** |
| M3 rows better against worse | 14 better, 13 worse, 3 unclear, 0 same | go on 3 to 1, no if not more | between, by one row |

Counts: right 23, another pathway 7, repeat 1, wrong 14, unclear 3.
Close calls do not change it. Give all 3 unclear, the repeat, the 2 steps told backwards in row 16 and the 3 allantoate steps to
"right": M1 is 32 of 48 = 67% (between), M2 is 16 of 48 = 33% (still no). If row 23 is called worse, M3 is 14 to 14 and also a no.

By kind: bridge 4 right, 1 other pathway, 1 unclear, 0 wrong (6 steps, 4 rows: too few to judge). Extend 19 right of 42, all 14 wrong.

## Wrong ones by cause

| Cause | Steps | Count |
|---|---|---|
| No such enzyme in the organism (bacterial, plant or other) | 6 r31, 11 r9, 11 r10, 14 r41, 17 r20, 17 r16, 21 r21, 23 r11, 30 r3, 30 r4 | 10 |
| Real step, told backwards | 16 r38, 16 r37 | 2 |
| Step misread or made up | 9 r23, 12 r3 | 2 |

6 r31, 14 r41 and 21 r21 are also told backwards. Other pathway: past the title's molecule into its breakdown (4 r5, r6, r7, 20 r9),
a neighbour product (2 r4, r5), a side use of the last product (14 r51).

## What the file could have told, in general

| Sign in the file | Hits | Worth |
|---|---|---|
| A reversible dashed step read against its written direction | 6: 5 wrong, 1 repeat, 0 right | clean here |
| Quote note says another species, not confirmed in this one | 2: both other pathway | clean here |
| KEGG map step with no word on the organism's genes | 3: all wrong, all also read backwards | clean, adds nothing to the first |
| Route already made the title's molecule (names must match: "ABA" did not) | 4: all other pathway | by hand, not coded |
| Note "no gene" for a full EC number | 7: 4 wrong, 3 right (3 r10, 25 r1, 27 r18) | loses right steps |
| Note "no gene" with an open or missing EC number | 5: 3 right, 2 unclear | must not be used |
| No source, proposed by the search loop | 4: 2 wrong, 2 right | no use alone |
| Enzyme without a UniProt id | 42: 20 right, 14 wrong | no use alone |

No sign in the file for 12 r3 and 23 r11 (a paper sentence, no organism note), nor for 14 r51.
Tried by hand on the same 48: leave out the backward ones, the species ones, the ones past the title and the full EC "no gene" ones, with
the steps that hang on them. 25 steps are left, 18 right (72%), 4 wrong or other (16%). Still under the "go on" marks, and fitted after the
labels were seen, so it proves nothing.

## Steps

Numbers are this job's own row numbers (`rows.json`). "As told" is the direction in which the rule reads the step (`d.py`).

| Row | Pathway, organism | Step | As told | Label | Record and reason |
|---|---|---|---|---|---|
| 1 | Benzyl alcohol biosynthesis, petunia (g_29) | r15 | Phe to benzoic acid | right | Lumped. UniProt C8YNG6 (KAT1), I3PB37 (4CL1); web PMC3479573 (search summary) |
| 2 | 2-Methyl-1-propanol biosynthesis, melon (g_30) | r4 | leucine to 3-methylbutanal | other pathway | RHEA:18321 + RHEA:54360, UniProt D7F4K4. Leucine gives isoamyl alcohol; isobutanol comes from valine (web review, search summary) |
| 2 | | r5 | 3-methylbutanal to isoamyl alcohol | other pathway | RHEA:18529. Same reason |
| 3 | Selenomethionine biosynthesis, Arabidopsis (g_94) | r13 | serine to O-acetylserine | right | RHEA:24560, UniProt Q42588; in pathway PWY-6936 (mirror page) |
| 3 | | r12 | O-acetylserine to selenocysteine | right | KEGG R03601, EC 2.5.1.47 has ath genes; UniProt P47998 lists the sulphur form only |
| 3 | | r10 | selenocysteine to selenocystathionine | right, close call | KEGG R04946, UniProt P55217. The plant enzyme prefers O-phosphohomoserine to the succinyl donor drawn |
| 4 | Allantoic acid biosynthesis, Arabidopsis (g_95) | r5 | ureidoglycine to ureidoglycolate | other pathway | RHEA:25241, Q8GXV5. Real, but breakdown of the title's molecule |
| 4 | | r6 | ureidoglycolate to hydroxyglycine | other pathway | RHEA:19809, Q8VXY9. Same |
| 4 | | r7 | hydroxyglycine to glyoxylate | other pathway | RHEA:19809 (net), Q8VXY9. Same |
| 5 | NAD Metabolism, yeast (j220_new 124) | r29 | ACMS to quinolinate | right | RHEA:25147, UniProt P47096 (spontaneous) |
| 6 | Butyrate Metabolism, human (r02) | r31 | butanoyl phosphate to butanoate | wrong | EC 2.7.2.7: no human entry in UniProt, no hsa gene in KEGG cache. Also backwards |
| 7 | Allantoin Degradation (Anaerobic), E. coli (r12) | r2 | allantoate to ureidoglycolate | right | Two steps in one: RHEA:27485 + RHEA:25241, P77425, P75713 |
| 8 | Taurine and hypotaurine, human (r19) | r9 | thiocysteine to Cys + sulfur | unclear | No such reaction in Rhea, none seen in the Reactome search |
| 9 | Lipopolysaccharide Biosynthesis III, E. coli (r21) | r23 | Kdo2-lipid A to lipid A | wrong | Next step is heptose addition: RHEA:28402, P24173. No removal of Kdo found in Rhea |
| 10 | Acylcarnitine synthesis, human (r23) | r1 | esters to carnitine + acyl groups | repeat | General form of confirmed r6: RHEA:21136, P43155. Also told backwards |
| 11 | Dopamine degradation, human (live_c) | r9 | DOPAC to ring-opened semialdehyde | wrong | RHEA:15633, EC 1.13.11.15: only bacterial Q05353, no human entry |
| 11 | | r10 | semialdehyde to tricarboxylate | wrong | RHEA:15681, EC 1.2.1.60: next step of the same bacterial route |
| 12 | Allantoin biosynthesis, Arabidopsis (g_77) | r3 | ureide to xanthine | wrong | Ureides are made from xanthine: RHEA:21132, 21368, 23736, 26301 (confirmed in the same file) |
| 13 | IDO metabolic pathway, human (w08) | r6 | ACMS to quinolinate | right | Reactome R-HSA-197187, RHEA:25147 |
| 14 | Lysine degradation, human (p_10) | r51 | acetyl-CoA to acetate | other pathway | RHEA:20289, Q8WYK0 (fatty acid metabolism), KEGG R00227 (pyruvate metabolism) |
| 14 | | r41 | acetate + 5-aminopentanoate to 5-acetamidopentanoate | wrong | RHEA:42512, EC 3.5.1.63: no human entry, no hsa gene. Backwards, joined by acetate |
| 15 | Bile acid biosynthesis, human (p_14) | r13 | 24-hydroxy to 24-oxo CoA ester | right | RHEA:47088, P51659 (HSD17B4) |
| 16 | Amino sugar metabolism, human (p_21) | r36 | GlcNAc-6-P to GlcNAc-1-P | right | RHEA:23804, O95394 |
| 16 | | r38 | UDP-GalNAc to GalNAc-1-P | wrong | RHEA:34363, Q16222 runs the other way |
| 16 | | r37 | GalNAc-1-P to GalNAc | wrong | RHEA:12617, Q01415 is a kinase: runs the other way |
| 17 | Phenylketonuria, human (p_26) | r20 | prephenate to arogenate | wrong | KEGG R01731, EC 2.6.1.78: no human entry |
| 17 | | r16 | arogenate to phenylalanine | wrong | KEGG R00691, EC 4.2.1.51 and 4.2.1.91: no human entry, no hsa gene |
| 18 | Acetaminophen metabolism, human (p_27) | r3 | NAPQI + GSH to cysteine and mercapturate forms | right | Lumped. Reactome R-HSA-9753280, R-HSA-9753676 |
| 19 | Tryptophan metabolism, human (p_8) | r54 | 2-aminomuconate to 2-oxoadipate | unclear | KEGG R01937 is on the reference map; no hsa gene; Reactome R-HSA-71240 stops at aminomuconate |
| 19 | | r53 | 2-oxoadipate to glutaryl-CoA | right | RHEA:30795, Q96HY7, Reactome R-HSA-9858590 |
| 20 | Abscisic acid biosynthesis, Arabidopsis (s_aba) | r9 | ABA to phaseic acid | other pathway | RHEA:12897, O81077: abscisic acid degradation |
| 21 | Vitamin B6 metabolism, human (s_b6) | r21 | isopyridoxal + H2O2 to pyridoxine | wrong | RHEA:14497, EC 1.1.99.9: no human entry, no hsa gene. Backwards, joined by hydrogen peroxide |
| 22 | Carotenoid biosynthesis, Arabidopsis (s_carotenoid) | r1 | IPP + DMAPP to GGPP | right | Lumped. RHEA:22408, 19361, 17653, P34802 |
| 23 | Alpha-linolenic and linoleic acid, human (s_omega3) | r11 | oleic acid to linoleic acid | wrong | EC 1.14.19.6: no human entry; O95864 calls linoleic acid essential |
| 23 | | r38 | C24:5n-6-CoA to C22:5n-6 | right | Reactome R-HSA-2046101 |
| 24 | Phaseic acid biosynthesis, Arabidopsis (s_phaseic) | r5 | 8'-hydroxy-ABA to phaseic acid | right | KEGG R07576, UniProt O81077 |
| 25 | Phytanic acid oxidation, human (s_phytanic) | r1 | phytanate to phytanoyl-CoA | right | RHEA:21380, Reactome R-HSA-389622, O14975 |
| 25 | | r4 | pristanal to pristanate | right | RHEA:44016, Reactome R-HSA-389609, P51648 |
| 25 | | r5 | pristanate to pristanoyl-CoA | right | RHEA:47264, O14975 |
| 26 | Pterin biosynthesis, Arabidopsis (s_pterin) | r20 | dihydroneopterin triphosphate to dihydroneopterin | right, close call | KEGG R04620 and M00126. In the plant probably two steps (RHEA:25302, Q9CA40) |
| 26 | | r21 | dihydroneopterin to hydroxymethyl form | right | RHEA:10540, Q9SF23 |
| 27 | Uracil Degradation III, E. coli (213) | r16 | peroxyaminoacrylate to aminoacrylate | unclear | Records disagree: KEGG R09982 (eco b1010) has it, UniProt P75897 makes aminoacrylate directly and P0AFQ5 gives RutC another job |
| 27 | | r17 | aminoacrylate to 3-oxopropanoate | right | RHEA:34947. UniProt gives it to RutC (P0AFQ5), not RutD as drawn |
| 27 | | r18 | 3-oxopropanoate to 3-hydroxypropanoate | right | RHEA:26438, P75894, P39831 |
| 28 | Sphingolipid metabolism, human (w02) | r8 | dihydroceramide to ceramide | right | Reactome R-HSA-428259, O15121 |
| 29 | Glycerol Metabolism II, E. coli (113) | r2 | glycerol 3-phosphate to DHAP | right | RHEA:18977, P13035, P0A9C0 |
| 30 | D-Glucarate and D-Galactarate Degradation, E. coli (118) | r3 | ketodeoxyglucarate to 2,5-dioxopentanoate | wrong | EC 4.2.1.41: no E. coli entry, no eco gene. E. coli cleaves it: RHEA:27726, P23522 |
| 30 | | r4 | 2,5-dioxopentanoate to 2-oxoglutarate | wrong | KEGG R00264. Hangs on r3; EC 1.2.1.26 has no E. coli entry |

## Rows, route with the added steps against the route without

| Row | Verdict | Why |
|---|---|---|
| 1 | better | gains its real start |
| 2 | worse | leucine steps taken from yeast, for another alcohol |
| 3 | better | gains the way in from serine |
| 4 | worse | tells three breakdown steps under a biosynthesis title |
| 5 | better | the bridge joins tryptophan to the NAD part |
| 6 | worse | starts with an enzyme humans lack |
| 7 | better | gains the next stage |
| 8 | unclear | the only added step has no record |
| 9 | worse | ends on a step that does not happen |
| 10 | worse | takes the product apart before making it |
| 11 | worse | goes on into a bacterial route |
| 12 | worse | starts by making the start from the product |
| 13 | better | reaches quinolinate |
| 14 | worse | runs on through acetate into a bacterial step backwards |
| 15 | better | gains the next beta-oxidation step |
| 16 | worse | one right start, then two salvage steps backwards |
| 17 | worse | starts with plant and bacterial steps in a human disease |
| 18 | better | tells how the toxic product is cleared |
| 19 | unclear | joins the glutarate part, but over a step with no known human enzyme |
| 20 | worse | goes past abscisic acid into its breakdown |
| 21 | worse | a step joined only by hydrogen peroxide |
| 22 | better | gains its real start |
| 23 | unclear | one right end, one false start |
| 24 | better | reaches the title's molecule |
| 25 | better | right on both ends |
| 26 | better | the bridge joins the two confirmed steps |
| 27 | better | reaches the end product, one stage disputed |
| 28 | better | gains the step before |
| 29 | better | gains the next stage |
| 30 | worse | goes the way other bacteria go, not E. coli |

## Not checked, and limits

- UniProt "no entry" means no reviewed entry for that EC number and organism. It is strong but not proof.
- KEGG was read from the cache only. The map listing of the selenium pathway was not there.
- The four web searches gave short summaries. The pages behind them were not opened (rows 1, 2, 3, 19).
- Species of the paper steps was taken from the file's own note, the papers were not read.
- One slip: the first look at `pick.json` printed the rule's result (name, step ids, no molecules) for three of the 9 clean names:
  g_10, g_100, g_26. Their saved runs were not opened and nothing about them was labelled.
