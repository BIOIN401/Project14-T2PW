# plant01: rows 1 to 20 of slim-1to100-v2, compared with online references

Runs: `C:/t/vis-runs/slim-1to100-v2/runs`. Drawings rendered to `C:/t/slimfetch/cmp/plant01/png/`.
Helper output kept in this folder: `dump_all.txt` (every step), `c*.txt` (compact lists), `ref/` (KEGG pages,
KEGG organism EC lists, PathBank step lists, two PMC full texts).

How I counted:
- A reference step is matched by its main compounds. Duplicates in the output count once.
- Fatty acid rows (1, 4, 11, 13, 14, 17) use one template from KEGG M00082 + M00083 + the organism map
  (ath00061 or csat00061): 10 shared steps (ACC, MCAT, KAS III, then KAR, HAD, ENR for C4, then one generic
  elongation round KAS, KAR, HAD, ENR) plus the steps that make that acid (thioesterase, KAS II, desaturase).
- "Wrong solid" = a solid (stated or filled) step that is not part of making the named compound, runs the wrong
  way, or is absent from that organism. Steps that feed a real alternative route are listed as extras, not wrong.
- "EC not in genome" means the EC is missing from KEGG `link/enzyme/<org>` for that organism.
- PathBank: the helper does not print species. I name the entry I read and say when its enzyme names show
  another kingdom. PathBank, SMPDB and MetaCyc web pages were not tried (403 by rule).

---

## Row 1. Hexadecanoic acid biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00082, M00083, ath00061 (KAS III K00648 EC 2.3.1.180, FatB K10781, FatA K10782),
KEGG R01706, R10707. PathBank PW000797 "Palmitate Biosynthesis" (enzyme names look bacterial, NADH ENR;
cross-check only, no plant entry found).

Counts: reference 11, matched solid 10, matched possible 1, missing 0, wrong solid 0.

- Missing: none by compounds.
- Wrong enzyme: the KAS III step is drawn as acetyl-CoA to acetyl-ACP (r4, EC 2.3.1.38, possible) then
  acetyl-ACP + malonyl-ACP (r7, EC 2.3.1.41). The plant step is acetyl-CoA + malonyl-ACP to acetoacetyl-ACP
  (R10707, EC 2.3.1.180, present in ath00061). EC 2.3.1.38 is not in the ath genome.
- Wrong enzyme: r2 (thioesterase copy) carries EC 2.3.1.85 (animal FAS) and a broken name "Hexadecanoyl-[acp}".
  r1, r2, r3 are three copies of the same FatB step.
- Possible confirmed by reference: r13 HAD in the elongation round (EC 4.2.1.59, ath00061). Could be solid.
- Possible wrong: r4 (EC not in ath genome).
- Gap: the elongation round ends at generic "Acyl-[acyl-carrier protein]"; nothing links it to Hexadecanoyl-[acp].
- Off topic: transports t1 to t3 (cutin precursor export by ABCG32). The only paper (PMID 33756108) is about cutin
  export; every solid synthesis step came from KEGG.

Drawing faults: three separate Hexadecanoyl-[acp] nodes (R1, R2, R3). Transports T1 to T3 drawn as
"same place on both sides". Legend and dashes fine.

## Row 2. Ascorbate biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00114 (8 steps, complete in ath), ath00053. PathBank PW064822 "Ascorbate Biosynthesis" is the
animal gulonolactone route (regucalcin, gulonolactone oxidase) and PW000793 is bacterial; no plant entry found.

Counts: reference 8, matched solid 8, matched possible 0, missing 0, wrong solid 6.

- Matched: PMI r15, PMM r16, GMP r61, GME r10, GGP r5 (also r17 as R07678), GPP r6/r33, L-GalDH r2/r60,
  GLDH r3/r7/r22/r62. Lumps r1 (GDP-Man to L-Gal) and r4 (D-glucose to ascorbate) are notes only.
- Wrong solid: r14 and r24 (dehydroascorbate recycling, not synthesis); r32 (monodehydroascorbate
  disproportionation); r63 (ascorbate oxidase, breakdown); r23 ascorbate to L-xylo-hexulonolactone (KEGG R00647
  written backwards, wrong direction); r64 ascorbate + NAD+ to monodehydroascorbate (MDHAR run backwards).
- Extra but real: r11 GDP-Man to GDP-L-gulose (R07672, gulose branch).
- Possible confirmed: r66 GDP-L-gulose to GDP-L-galactose (R07673). r8, r9 repeat solid steps.
- Possible wrong: about 30 map00053 steps from animal and bacterial routes (glucuronate, gulonate, glucarate,
  arabinose, arabinonate, r20 to r58).
- Format: r59 has no input ("-> D-Fructose 6-phosphate").

Drawing faults: ascorbate and L-galactono-1,4-lactone each appear as 3 or 4 separate nodes (one per place);
R59 has no substrate. Notice "42 dashed steps of 66 not drawn" is shown. No cut-off.

## Row 3. Sucrose biosynthesis, Arabidopsis thaliana. Status: ok

References: PathBank PW000841 "Sucrose Biosynthesis" (5 steps, plant enzyme names such as UGP3; species not
printed), KEGG ath00500 (SPS 2.4.1.14, SPP 3.1.3.24), ath00010 (FBPase 3.1.3.11, PGI 5.3.1.9).

Counts: reference 6, matched solid 6, matched possible 0, missing 0, wrong solid 15.

- Matched: FBPase r73, PGI r8/r23, PGM r69, UGPase r16, SPS r6/r22/r71/r72, SPP r7/r25/r70.
- Wrong solid: r1 sucrose synthase in the cleavage direction; r2 invertase; r3 cellulose; r4 callose;
  r5 UDP-Glc to Glc-1-P (UGPase backwards); r12 SBPase; r28 ADP-glucose pyrophosphatase; r29, r30, r31, r41,
  r75 starch steps; r38 sucrose-6-P hydrolysis; r39 maltose to amylose; r77 glucose + fructose to sucrose
  (invertase run backwards).
- Extras that feed the route: r21 fructokinase, r26 sucrose synthase toward sucrose, r74 hexokinase.
- Possible: r9 duplicates PGM. Most of the 61 possible steps are trehalose, cellulose, starch and bacterial
  sugar reactions from map00500 (r13 to r68).
- Wrong species in regulation: regulators from cotton (GhSUS2, GhCPK84, GhCPK93), rice (OsSUS1, OsGSK3,
  OsmiR5519), maize (Opaque2) and cassava (MeERF72, cassava sucrose synthase 1). The enzyme label
  "Homologues of sucrose-phosphatase (LOC_OS01G27880.1)" is a rice gene id.

Drawing faults: the foreign-species regulators above are drawn. Very tangled main chain with repeated
sucrose, glucose 6-phosphate and fructose 6-phosphate nodes. No cut-off.

## Row 4. Octadecanoic acid biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG ath00061 (R07762 to R07765 for 16:0-ACP to 18:0-ACP, R08163 FatA), M00082, M00083.
No PathBank entry found (only stearate oxidation and unsaturated fatty acid entries).

Counts: reference 15, matched solid 4, matched possible 1, missing 10, wrong solid 3.

- Matched solid: r14 KAS II, r13 KAR, r11 ENR, r10 FatA thioesterase.
- Matched possible: r12 HAD, which carries the wrong EC 2.3.1.- (should be 4.2.1.59). Could be solid.
- Missing: the whole FAS core up to hexadecanoyl-ACP (ACC, MCAT, KAS III, KAR, HAD, ENR, and the elongation
  round).
- Wrong solid: r1 cis-OPDA to JA (OPR3), r2 JA to JA-Ile (JAR1), r5 alpha-linolenic acid to
  2-hydroxy-octadecanoic acid. These come from off-topic papers (nectar secretion, 2-hydroxy fatty acids).
- Possible wrong: r3, r4, r6, r7 (nectary starch, sucrose, invertase), r8, r9.
- Enzymes for r10 to r14 are "unknown protein".

Drawing faults: compartments "Leaf oil bodies" and "Parenchymal cells" drawn as boxes inside the cell; most
of the canvas holds off-topic content. No cut-off.

## Row 5. Arginine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: PathBank PW122371 "Arginine biosynthesis" (chloroplastic enzyme names, plant), KEGG M00028 and
M00844 (both complete in ath), ath00220.

Counts: reference 10, matched solid 10, matched possible 0, missing 0, wrong solid 19.

- Matched: NAGS r6/r21/r68, NAGK r2/r7/r22/r67, NAGPR r8/r23/r66, NAOAT r24/r64, ArgJ r3/r69, NAOD r9,
  CPS r27/r47, OTC r26/r65, ASS r28/r41, ASL r29/r48.
- Wrong direction: r51 written as N-acetylglutamate semialdehyde to N-acetylglutamyl phosphate (KEGG R03443
  orientation); r66 has it right.
- Wrong organism: r19 L-ornithine to putrescine by ODC (EC 4.1.1.17 is not in the ath genome).
- Wrong solid (not arginine synthesis): r12, r13, r14, r16, r35, r36, r38 (polyamines), r15 (GAD), r17, r18
  (proline), r30 (arginase), r32, r33, r34 (ornithine and glutamate catabolism), r46 (AST), r52
  (N-acetylcitrulline), r70 (urease), r85 (acetyl-CoA synthetase), plus r19 above.
- Possible: r25, r49, r73 to r80 repeat solid steps. Possible wrong: r58 to r62 (LysW route, archaea and
  Thermus), r57 (acetylornithine transcarbamylase, bacterial), r63 and r71/r72 (NO synthase), r20 lysine
  decarboxylation.

Drawing faults: 6730 px wide, unreadable at overview scale. Plastid and chloroplast stroma are two separate
bands holding parts of the same pathway. ODC drawn in the cytosol band.

## Row 6. Proline biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00015, ath00330 (OAT 2.6.1.13, P5CR 1.5.1.2). No PathBank entry found.

Counts: reference 5, matched solid 5, matched possible 0, missing 0, wrong solid 11.

- Matched: G5K r11, GSA dehydrogenase r12, spontaneous GSA to P5C r13, P5CR r2, OAT r67 (r19 duplicate).
  Lumps r8 and r9.
- Wrong enzyme: r2 carries EC 1.5.1.12 (P5C dehydrogenase number) and both NADH and NADPH as inputs.
- Wrong solid: r4 and r62 (P5C or GSA to glutamate, catabolic), r14 (peptide hydrolysis), r18 (ADC),
  r21 (proline to pyrroline-2-carboxylate), r23 (prolyl hydroxylase), r25 (agmatine), r30, r34, r79
  (hydroxyproline breakdown), r64 (SAM decarboxylase).
- Extra that feeds ornithine: r5/r63 arginase.
- Possible wrong: r43, r44 (octopine, nopaline), r47 (ornithine cyclodeaminase, bacterial), r54 (proline
  racemase), creatine steps r55 to r59.

Drawing faults: whole equation sides drawn as single molecule nodes ("L-Ornithine + 2-Oxoglutarate",
"L-Glutamate 5-semialdehyde + NAD+ + H2O", "S-Adenosyl-L-methionine + H+", "L-Arginine + H2O"). The main
chain reads as proline breakdown (proline to hydroxyproline to glutamate). No cut-off.

## Row 7. Benzaldehyde biosynthesis, Petunia x hybrida. Status: ok

References: PMC8924275 (PMID 35292635, petunia benzaldehyde synthase; full text names PAL, CNL, CHD, KAT1, BS).
Petunia is not in KEGG. No PathBank entry found.

Counts: reference 6, matched solid 5 (one lump), matched possible 0, missing 0, wrong solid 10.

- Matched: PAL r11, CNL r12/r22, CHD hydratase + dehydrogenase lumped as r13 (one match covering two steps),
  KAT r14, BS r9 (benzoyl-CoA to benzaldehyde). r24 is a lump of r13 + r14.
- Wrong solid (downstream of benzaldehyde or not a compound): r1 benzyl acetate, r2 benzyl benzoate,
  r3 benzyl salicylate, r4 SA, r5, r6 conjugates, r7 Phe to benzyl alcohol lump, r10 benzaldehyde reductase,
  r15 methyl salicylate, r17 "cinnamate-CoA ligase to benzoyl-CoA" (an enzyme name used as a compound).
- Extras on a side branch: r8 benzoic acid to benzoyl-CoA, r26 benzoyl-CoA to benzoic acid (TE1).
- Possible: r19 to r21 and r23 (non-oxidative route; the paper does not support it for petunia). r29 to r35
  repeat solid steps. r16 uses the enzyme name as a product.

Drawing faults: core steps R13 and R14 are drawn faded as neighbour steps. "cinnamate-coenzyme A (CoA) ligase"
drawn as a molecule node (R16, R17).

## Row 8. Ethanol fermentation, Arabidopsis thaliana. Status: ok

References: KEGG ath00010 (PDC K01568 EC 4.1.1.1, ADH1 EC 1.1.1.1), PMC6436157 (PMID 30861072).
PathBank PW002448 "Ethanol Fermentation" read; enzyme names are animal (muscle PFK, PKLR), not plant; PDC and
ADH steps agree.

Counts: reference 2, matched solid 2, matched possible 0, missing 0, wrong solid 4.

- Matched: r2 PDC, r3 ADH.
- Wrong solid: r1 LDH (lactate fermentation), r5 ALDH (acetaldehyde to acetate), r7 NAD-malic enzyme, r8
  oxaloacetate to pyruvate with EC 1.1.1.40 (that EC is NADP-malic enzyme, which uses malate).
- Possible: r4 ADH backwards (fine as dashed), r6 malate dehydrogenase.
- Glycolysis to pyruvate is not drawn (not counted).

Drawing faults: none seen. Small and readable.

## Row 9. Serine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00020 (phosphorylated route), ath00260 (SHMT 2.1.2.1, GDC 1.4.4.2/2.1.2.10/1.8.1.4,
SGAT 2.6.1.45, HPR 1.1.1.29/1.1.1.81, glycerate kinase 2.7.1.31; no 3.1.3.38 in ath). PathBank PW000809
read; enzyme names are E. coli (SerA with alpha-ketoglutarate reductase); phosphorylated steps agree.

Counts: reference 7, matched solid 6, matched possible 1, missing 0, wrong solid 23.

- Matched solid: PGDH r1, PSAT r2/r8, PSP r3, GDC r5 (r42 to r44 are its sub-steps), SHMT r6/r32,
  hydroxypyruvate and serine aminotransfer r14 (but written serine-consuming, wrong direction for this pathway).
- Matched possible: r23/r24 glycerate to hydroxypyruvate. Could be solid.
- Wrong solid: r4 3-PGA to glycerate with glycerate kinase EC (backwards), r15 hydroxypyruvate to glycerate
  (photorespiratory direction), r16, r17 glutamine, r22, r29 D-serine, r30 sarcosine, r31, r46 threonine
  aldolases, r33 threonine deaminase, r34, r36, r37, r38, r79 threonine branch (r37, r38 also backwards),
  r35 and r81 glycolysis, r41 tryptophan synthase, r73, r75, r76, r77 (r77 GOGAT backwards), r102 PEPCK.
- Extras that feed glycine (photorespiration): r10, r11, r18, r26.
- Possible wrong: many map00260 steps (choline, betaine, creatine, cysteine, aminoacetone).

Drawing faults: GDC step R5 faded as neighbour although it feeds serine. The "location not stated" band is a
large tangle of off-pathway steps; the core route sits in the Plastid band. A band is named
"Chloroplasts, nuclei, and cytoplasm".

## Row 10. Threonine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00018 (complete in ath). PathBank PW122449 (2 steps, HSK and TS; agrees) and PW000817
(E. coli style, threonine dehydrogenase; not used).

Counts: reference 5, matched solid 5, matched possible 0, missing 0, wrong solid 7.

- Matched: AK r3, ASADH r4, HSDH r5, HSK r6, TS r17 (r1 duplicate from the paper).
- Wrong solid: r2 cystathionine gamma-synthase (methionine branch), r13 threonine aldolase, r15 threonine
  deaminase, r72 pyruvate + H2S to cysteine (breakdown run backwards), r73, r74, r75 cysteine steps.
- Possible: r56, r57 repeat r1, r2. The other 64 possible steps are glycine, serine, choline and branched-chain
  map steps; none confirmed.

Drawing faults: threonine drawn twice (main chain and plastid). No cut-off.

## Row 11. Tetradecanoic acid biosynthesis, Camelina sativa. Status: ok

References: KEGG csat00061 (FatB K10781 EC 3.1.2.14/3.1.2.21), R08159 (tetradecanoyl-ACP thioesterase),
M00082, M00083. No PathBank entry found.

Counts: reference 11, matched solid 2, matched possible 0, missing 9, wrong solid 7.

- Matched solid: r7 ACC, r1 KAS III (drawn faded as neighbour).
- Missing: MCAT, KAR, HAD, ENR, the elongation round, and the 14:0-ACP thioesterase. Nothing makes
  tetradecanoic acid; it only appears as the input of possible r14.
- Wrong solid: r2 16:0-ACP to 18:0-ACP, r3 16:0-ACP to palmitic acid, r4, r5, r15, r16, r17 (TAG assembly,
  downstream of the acid).
- Possible: r13 "MCFAs + ACP -> ACP" is a garbled thioesterase; r14 LACS is downstream; r8, r12 duplicates.

Drawing faults: broken characters in labels ("?cyl-ACP synthase III", "four-carbon ?cyl-ACP"; the beta sign is
lost). KAS III drawn faded.

## Row 12. Histidine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00026, ath00340. PathBank PW000810 "Histidine Biosynthesis" (10 steps; bifunctional enzyme
names suggest bacteria) agrees step for step.

Counts: reference 10, matched solid 10, matched possible 0, missing 0, wrong solid 2.

- Matched: r7 ATP-PRT, r8 PR-ATP pyrophosphohydrolase, r9 PR-AMP cyclohydrolase, r10 isomerase, r11 IGP
  synthase, r12 IGPD, r13 HPA, r5/r1 histidinol-phosphate phosphatase, r14, r15 histidinol dehydrogenase.
- Wrong solid: r6 inositol 1-phosphate to inositol (side activity of the same phosphatase), r17
  gamma-glutamylcysteine.
- Possible wrong: r16 to r44 histidine breakdown, carnosine, histamine (animal and bacterial); r3 ascorbate
  step.

Drawing faults: histidinol-phosphate and histidinol appear as separate plastid nodes (R1, R5), so the
phosphatase product is not joined to R14. No cut-off.

## Row 13. Palmitoleic acid biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG ath00061 R08161 (16:0-ACP desaturase, EC 1.14.19.2, K03921 in ath), R08162 (16:1-ACP
thioesterase), M00082, M00083. Abstract PMID 32796124 (FAD5 converts 16:0 to 16:1). No PathBank entry found.

Counts: reference 12, matched solid 1, matched possible 0, missing 11, wrong solid 0.

- Matched: r1 palmitic acid to palmitoleic acid (FAD5). KEGG puts this desaturation on 16:0-ACP with a SAD-family
  enzyme; the run's enzyme and substrate form differ.
- Missing: the FAS core to 16:0-ACP and the 16:1-ACP thioesterase.
- Possible: r2 repeats r1.

Drawing faults: the same step is drawn twice, solid in Plastid and dashed in "location not stated".

## Row 14. Dodecanoic acid biosynthesis, Camelina sativa. Status: ok

References: KEGG csat00061 (FatB, EC 3.1.2.21 acyl-ACP thioesterase for C8 to C12), M00082, M00083.
No PathBank entry found (only a drug pathway).

Counts: reference 11, matched solid 1, matched possible 0, missing 10, wrong solid 0.

- Matched: r1 dodecanoyl-ACP to dodecanoic acid (EC 3.1.2.14 given; the medium-chain FatB number is 3.1.2.21).
- Missing: the whole FAS core.
- Possible: r2 repeats r1 but has no acyl-ACP input.

Drawing faults: R2 shows H2O as its only main input.

## Row 15. Acetaldehyde biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG ath00010 (PDC EC 4.1.1.1, ADH EC 1.1.1.1). No PathBank entry found.

Counts: reference 2, matched solid 2, matched possible 0, missing 0, wrong solid 12.

- Matched: r2 PDC, r4 ADH (ethanol to acetaldehyde).
- Wrong solid: r3 ADH toward ethanol (consumes the product), r7, r8 acetate to acetyl-CoA, r9 acetaldehyde to
  acetate, r10, r11, r12 acetyl-CoA sources, r14 phenylalanine to phenylacetaldehyde, r15 phenylacetaldehyde to
  2-phenylethanol, r16 phenylalanine to lignin, r17 acetyl-CoA to Leu, r28 citrate synthase. The paper
  (PMID 41276009) is about 2-phenylethanol; phenylacetaldehyde was taken for acetaldehyde.
- Possible: r5 repeats r9; r18 acetylating acetaldehyde dehydrogenase (EC 1.2.1.10, not in ath genome) wrong.

Drawing faults: crowded "location not stated" band; same steps repeated across five compartment bands.

## Row 16. Aminobutyric acid (GABA) biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG ath00250 and ath00650 (GAD K01580), ath00330 (ADC 4.1.1.19, agmatine iminohydrolase 3.5.3.12,
N-carbamoylputrescine amidase 3.5.1.53, no ODC). PathBank PW126626 (GAD step) and PW126930 "GABA shunt I"
(species not shown); both agree on GAD.

Counts: reference 6, matched solid 6, matched possible 0, missing 0, wrong solid 7.

- Matched: GAD r3, ADC r10, AIH r11, NLP r12, putrescine to 4-aminobutanal r15, 4-aminobutanal to GABA r16.
  Lumps r13, r14.
- Wrong solid (GABA breakdown or substrate loss): r6 SSA to succinate, r7 SSA to 4-hydroxybutyrate, r24, r28,
  r29 GABA transaminases (r28 and r29 also carry EC 2.6.1.11, which is acetylornithine aminotransferase),
  r26 GABA to succinate lump, r23 glutamate to 2-oxoglutarate.
- Extras that feed putrescine: r8, r37, r47, r48, r49 polyamine back-conversion (r37 EC 1.5.3.11 not in ath).
- Wrong EC: r1, r23 GDH given as 1.4.1.2, which is not in the ath genome.
- Possible wrong: r51 ODC (no ODC in Arabidopsis); r19 to r21 proline to GABA route (not in KEGG ath).

Drawing faults: compartment bands named with several places ("Mitochondrion/endoplasmic reticulum",
"Mitochondrion/plastid and cytosol", "Plastid or endoplasmic reticulum"). Putrescine and 4-aminobutanal drawn
in many separate nodes.

## Row 17. Decanoic acid biosynthesis, Camelina sativa. Status: abstract_only

References: KEGG csat00061, R08158 (decanoyl-ACP thioesterase, EC 3.1.2.21), M00082, M00083.
No PathBank entry found.

Counts: reference 11, matched solid 1, matched possible 2, missing 8, wrong solid 8.

- Matched solid: r12 ACC.
- Matched possible: r1 KAS III, r11 10:0-ACP to decanoic acid. Both could be solid.
- Missing: MCAT, KAR, HAD, ENR, the elongation round.
- Wrong solid: r2 16:0-ACP to 18:0-ACP, r3 16:0-ACP to palmitic acid, r4, r5, r6, r7, r8, r10 (TAG assembly).
  The paper (PMID 28325847) is about a Cuphea DGAT, not Camelina acid synthesis.

Drawing faults: decanoic acid is reached only by a dashed step; the solid part is 16:0, 18:0 and TAG.

## Row 18. Butanoic acid biosynthesis, Arabidopsis thaliana. Status: ok

References: KEGG ath00650 holds no butanoate-forming step; the map00650 butanoate-forming enzymes
(EC 2.7.2.7, 2.3.1.19, 2.8.3.8) are absent from the ath genome. No PathBank entry found (Butyrate Metabolism
entries are human). No readable reference for this row, so missing steps are not judged.

Counts: reference 0 (none readable), matched solid 0, matched possible 0, missing not judged, wrong solid 6.

- Wrong solid: all six (r1, r2, r3, r6, r7, r12) are about indole-3-butyric acid and IAA, a different compound.
- Possible: r4, r5, r8, r9, r11, r13, r14 also IBA chemistry.
- Transports t1 to t4 (TOB1, PIN2, nitrate) are off topic.

Drawing faults: compound names taken from the paper's numbering ("carboxylic acid 2", "keto form 11").

## Row 19. Methylbutanal biosynthesis, Cucumis melo. Status: ok (no solid step)

References: KEGG cmo00290 and cmo00280 (BCAT EC 2.6.1.42 present in melon; EC 4.1.1.72 absent),
PMC8829073 (branched-chain volatiles in fruit, covers BCAT then decarboxylation, melon included).
No PathBank entry found.

Counts: reference 2, matched solid 0, matched possible 2, missing 0, wrong solid 0.

- Possible confirmed: r1 Ile + 2-oxoglutarate to 3-methyl-2-oxopentanoate (BCAT, CmBCAT1), r2 decarboxylation
  to 2-methylbutanal. r1 could be solid; the decarboxylase gene is not known in melon (EC not in genome).
- Note: the name could also mean 3-methylbutanal (from leucine); that route is not covered.

Drawing faults: none. Both steps dashed as they should be; the notice about no confirmed step is in summary.

## Row 20. Tryptophan biosynthesis, Arabidopsis thaliana. Status: ok

References: KEGG M00023 (complete in ath), ath00400. PathBank PW396378 "Tryptophan Biosynthesis" agrees.

Counts: reference 6, matched solid 6, matched possible 0, missing 0, wrong solid 17.

- Matched: AS r65, PAT r64, PAI r67, IGPS r22, TSA r5/r66, TSB r68/r69. r2, r3, r4 are paper lumps.
- Wrong solid (auxin and camalexin, downstream of Trp): r6, r7, r8 (r8 backwards), r9, r11 to r19, r24, r32,
  r35, r39.
- Possible wrong: kynurenine, serotonin, melatonin, crotonoyl-CoA steps (animal and bacterial).
- Wrong species labels: "Homologues of ... isomerase (Os02g0266000)" and "(Os09g0255400)" are rice gene ids
  from Plant Reactome projection.

Drawing faults: the main chain runs on past Trp into IAA, so the drawing reads as auxin synthesis. Rice gene
ids in enzyme labels.

---

## Totals

| row | name | organism | status | ref | matched solid | matched possible | missing | wrong solid |
|---|---|---|---|---|---|---|---|---|
| 1 | Hexadecanoic acid | A. thaliana | abstract_only | 11 | 10 | 1 | 0 | 0 |
| 2 | Ascorbate | A. thaliana | abstract_only | 8 | 8 | 0 | 0 | 6 |
| 3 | Sucrose | A. thaliana | ok | 6 | 6 | 0 | 0 | 15 |
| 4 | Octadecanoic acid | A. thaliana | abstract_only | 15 | 4 | 1 | 10 | 3 |
| 5 | Arginine | A. thaliana | abstract_only | 10 | 10 | 0 | 0 | 19 |
| 6 | Proline | A. thaliana | abstract_only | 5 | 5 | 0 | 0 | 11 |
| 7 | Benzaldehyde | Petunia x hybrida | ok | 6 | 5 (1 lump) | 0 | 0 | 10 |
| 8 | Ethanol fermentation | A. thaliana | ok | 2 | 2 | 0 | 0 | 4 |
| 9 | Serine | A. thaliana | abstract_only | 7 | 6 | 1 | 0 | 23 |
| 10 | Threonine | A. thaliana | abstract_only | 5 | 5 | 0 | 0 | 7 |
| 11 | Tetradecanoic acid | C. sativa | ok | 11 | 2 | 0 | 9 | 7 |
| 12 | Histidine | A. thaliana | abstract_only | 10 | 10 | 0 | 0 | 2 |
| 13 | Palmitoleic acid | A. thaliana | abstract_only | 12 | 1 | 0 | 11 | 0 |
| 14 | Dodecanoic acid | C. sativa | ok | 11 | 1 | 0 | 10 | 0 |
| 15 | Acetaldehyde | A. thaliana | abstract_only | 2 | 2 | 0 | 0 | 12 |
| 16 | Aminobutyric acid | A. thaliana | abstract_only | 6 | 6 | 0 | 0 | 7 |
| 17 | Decanoic acid | C. sativa | abstract_only | 11 | 1 | 2 | 8 | 8 |
| 18 | Butanoic acid | A. thaliana | ok | none readable | 0 | 0 | not judged | 6 |
| 19 | Methylbutanal | Cucumis melo | ok | 2 | 0 | 2 | 0 | 0 |
| 20 | Tryptophan | A. thaliana | ok | 6 | 6 | 0 | 0 | 17 |
| | **total** | | | **146** | **90** | **7** | **48** | **157** |

## Three most common causes of wrong or missing steps

1. **KEGG map fill-in adds whole-map neighbours as solid steps.** Breakdown steps, other amino acid branches and
   reverse-direction KEGG equations become solid; animal and bacterial map steps become possible. Rows 2, 3, 5,
   6, 9, 10, 12, 15, 16, 20. Reverse-written KEGG equations (R00647, R03443 and others) give wrong direction:
   rows 2, 3, 5, 9, 20.
2. **Off-target papers or a name mix-up decide the content.** The paper is about a downstream product, a
   different compound or another process, and its steps are drawn solid: row 1 (cutin export), 4 (jasmonate,
   nectar), 7 (benzyl alcohol, SA), 11 and 17 (TAG assembly), 15 (phenylacetaldehyde), 18 (indole-3-butyric acid
   for butanoic acid), 20 (auxin).
3. **Fatty acid rows lack the shared FAS core and the chain-length thioesterase.** When the paper does not state
   them, the fill-in does not add ACC, MCAT, KAS III and the KAR, HAD, ENR cycle, so the drawing does not reach
   the named acid. Rows 4, 11, 13, 14, 17 (48 missing steps, all of the missing count).

Also seen: foreign-species regulators and rice gene ids in Arabidopsis drawings (rows 3, 20); ODC used in
Arabidopsis, which has no ODC gene in KEGG (rows 5, 16).

---

## Where the wrong solid steps come from

Correction first: row 15 has 12 wrong solid steps, not 13 (r3 was counted twice). The wrong solid total is 157.

Method: for each step I read its status and its evidence in pathway.json. The source is the module named by
the first evidence entry, the one that created the step; later entries (Rhea, UniProt, a second KEGG note) are
corroboration added afterwards. Note wording was mapped to code by grep in `slim/t2pw_slim`:
"found by the search loop" = `llm/agent_ground.py`; "on a route to" and "chained to the pathway's stated and
filled steps" = `lookup/kegg.py` (on_route and grow); "joins A and B, which the pathway already has" =
`lookup/kegg_link.py` (bridge); "is one of N reactions that KEGG lists for" = `lookup/kegg_split.py`;
"KEGG module Mxxxxx" = the module frame in `lookup/kegg.py`; "AraCyc pathway" = `lookup/plantcyc.py`;
"direction turned" = `build/orient.py`. A stated step whose first entry is a paper PMID counts as paper extract.
Scripts: `srcdump.py`, `classify.py` in this folder.

### Wrong solid steps (157)

| source | count | rows | examples |
|---|---|---|---|
| paper extract (stated, paper PMID first) | 92 | 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 20 | row 4 r1 cis-OPDA to JA (PMID 30135692); row 15 r14 Phe to phenylacetaldehyde (PMID 41276009); row 20 r15 Trp to IAOx (PMID 41681602) |
| KEGG rule: grow (map, chained through a shared compound, KEGG's written direction) | 21 | 2, 3, 5, 6, 9, 10, 12, 20 | row 2 r23 ascorbate to L-xylo-hexulonolactone (R00647, map00053); row 9 r37 homoserine to aspartate semialdehyde (R01773, backwards); row 12 r17 gamma-glutamylcysteine (R00894, map00340) |
| agent loop (search loop: KEGG or Rhea reaction, or another paper) | 14 | 2, 6, 9, 16, 18 | row 2 r64 MDHAR run backwards (R00095); row 9 r77 Fd-GOGAT backwards (R00021); row 16 r28 GABA + pyruvate transamination (RHEA:32263) |
| KEGG rule: on_route (map, "on a route to" the target) | 13 | 2, 3, 5, 6, 9 | row 2 r24 dehydroascorbate reductase (R01108, "to ascorbate"); row 3 r30 starch phosphorylase (R02111, "to sucrose"); row 9 r30 sarcosine oxidase (R00610, "to serine") |
| KEGG rule: bridge (kegg_link, joins two compounds the pathway has) | 10 | 3, 5, 8, 9, 10, 15 | row 8 r7 malate to pyruvate (R00214); row 10 r72 pyruvate + H2S to cysteine (R00782); row 15 r28 citrate synthase (R00351) |
| KEGG rule: module frame | 3 | 11 | row 11 r15, r16, r17 TAG assembly (M00089 Triacylglycerol biosynthesis) |
| KEGG rule: split of a paper lump (kegg_split) | 2 | 20 | row 20 r32 IAN to IAA (R03093) and r35 IAOx to IAN (R04093), splitting the paper's auxin step r14; the first entry is a plain map note, the split note is the only promote reason |
| database fill: PlantCyc (AraCyc dump) | 1 | 3 | row 3 r75 starch phosphorylase (AraCyc "sucrose biosynthesis II") |
| unclear | 1 | 3 | row 3 r39 maltose to amylose (R05196): plain KEGG map note with no promote word; orient.py turned its direction |

Within paper extract, 39 of the 92 come from three rows whose papers are about another topic (row 5
polyamines and GABA from PMID 26909083 and 26284079, row 7 benzyl alcohol and SA from PMID 42443198, row 20
auxin from PMID 41681602). Rows 15 and 18 add 16 more (row 15 acetyl-CoA and phenylacetaldehyde steps, row 18 IBA).

### Matched solid steps (90), for comparison

One count per matched reference step; when several output steps match one reference step, the first one
listed in that row's section decides.

| source | count | rows |
|---|---|---|
| paper extract | 44 | 2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 20 |
| KEGG rule: module frame | 19 | 2, 6, 10, 12, 20 |
| agent loop (search loop) | 18 | 1, 4, 6, 11, 14, 17 |
| database fill: Plant Reactome | 6 | 2, 3, 20 (row 20 r65 is stated, but its first entry is Plant Reactome) |
| KEGG rule: on_route | 2 | 3, 10 |
| database fill: PlantCyc | 1 | 3 |
| KEGG rule: grow, bridge, split | 0 | |

Reading the two together: the module frame is almost clean (19 matched, 3 wrong, all from M00089 being taken
for an acid row). The map rules are the opposite: grow, on_route, bridge and split give 46 wrong against 2
matched. The agent loop is mixed (18 matched, mostly the fatty acid core in rows 1 and 4; 14 wrong). Paper
extract gives the most of both (44 matched, 92 wrong); the wrong ones follow off-target papers.
