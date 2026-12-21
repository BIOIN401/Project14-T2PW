# plant04: rows 61 to 80 of slim-1to100-v2, compared with online references

Runs: `C:/t/vis-runs/slim-1to100-v2/runs`. All 20 rows are Arabidopsis thaliana. Drawings are in
`C:/t/slimfetch/cmp/plant04/png/` (rows 64 and 68 have no drawing because the run failed). Helper output in this folder:
`compact.txt` (solid and possible lists), `dump_all.txt` (every step with enzymes and evidence ids), `src_all.tsv`
(source of every solid step), `verdicts.tsv` (my verdict per solid step), `ref/` (KEGG entries, reaction lists, the
KEGG ath EC list, Plant Reactome step lists `pr_*.txt`, PubMed searches and abstracts, PathBank find output
`pb_find.txt`). Scripts: `dump.py`, `compact.py`, `src.py`, `ecchk.py`, `rx.py`, `kegg.py`, `pr.py`, `prlist.py`,
`pm.py`, `ev.py` (copied from plant03), `tally.py`, `tally2.py` (source counts).

How I counted (same rules as plant01 to plant03):
- A reference step is matched by its main compounds. Duplicates in the output count once. A hidden summary step
  (`summary_of` set) is not counted. A lump that covers several reference steps counts as one match plus a note.
- "Wrong solid" = a solid (stated or filled) step that is not part of making the named compound, runs the wrong
  way, uses chemistry that is wrong, or is absent from Arabidopsis. In the counts I split it: "outside" = a real
  Arabidopsis reaction that is not part of the named pathway (downstream use of the product, a side branch, or an
  unrelated pathway from the same paper); the rest are true errors (organism, direction, chemistry). Steps that
  recycle or feed a precursor and are real in Arabidopsis are listed as extras, not wrong.
- "EC not in genome" = the EC is missing from KEGG `link/enzyme/ath` (`ref/ec_ath.txt`).
- A row whose compound Arabidopsis cannot make by any reference I could read gets reference 0.
- PathBank: `pb_steps.py find` was run once per row name (`ref/pb_find.txt`). No hit is an Arabidopsis pathway. Name
  hits are human or bacterial (for example PW000053 Vitamin B6 Metabolism, PW000037 Spermidine and Spermine
  Biosynthesis, PW012914 AMP Degradation (Hypoxanthine Route), PW126628 Creatine biosyntesis, Urea Cycle, Riboflavin
  Metabolism, Allantoin Degradation (Anaerobic)). No match at all for galactinol, pyridoxamine, raffinose,
  dihydroxyphenylacetic, agmatine, tryptamine, methanethiol, bilirubin, melibiose, lotaustralin. So "no PathBank
  entry found" holds for every row. PathBank, SMPDB and MetaCyc web pages were not tried (403 by rule).
- Plant Reactome ContentService was used for Arabidopsis (taxon 3702).

---

## Row 61. Galactinol biosynthesis. Status: ok (no paper)

References: KEGG R06214 (map00052; EC 2.4.1.123 has ath genes). Plant Reactome has no galactinol synthase reaction
listed under Stachyose biosynthesis (R-ATH-1119417). No PathBank entry found.

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 0.

- Matched: r1 UDP-galactose + myo-inositol to galactinol (galactinol synthase), filled by the search loop (KEGG).
- Note: the enzyme has no UniProt id although Arabidopsis GolS1 to GolS3 exist.

Drawing faults: none.

## Row 62. Pyridoxamine 5'-phosphate biosynthesis. Status: abstract_only

References: Plant Reactome R-ATH-1119534 "Pyridoxal 5'-phosphate salvage pathway" (PNP oxidase, PM kinase, PL kinase,
PMP oxidase); R-ATH-1119594 and KEGG M00916 (de novo PDX1/PDX2: R5P + G3P + Gln to PLP); KEGG map00750 reactions with
ath genes (R01909, R00173, R01911, R02494, R01708, R01710, R01711). PubMed PMID 21533842 (PLR1 reduces PL to PN in
Arabidopsis), PMID 26858304 (PDX3, PMP/PNP oxidase). No PathBank entry found (PathBank B6 hits are not plant).

Counts: reference 12, matched solid 10, matched possible 0, missing 2, wrong solid 2 (1 outside).

- Matched: r3 PN to PNP, r4 PM to PMP, r5 PL to PLP (SOS4 kinase, paper extract); r8 PNP to PLP, r9 PMP to PLP
  (PDX3, paper extract); r16 PLP to PL, r17 PNP to PN, r18 PMP to PM (phosphatase), r21 PM to PL, r22 PN to PL
  (search loop, KEGG). r13 and r14 are copies of r9 and r8.
- Missing: de novo PLP synthesis R5P + G3P + glutamine to PLP (PDX1/PDX2, the only de novo route); PL to PN (PLR1).
- Wrong solid: r24 PN + NADP+ to PL (EC 1.1.1.65) runs against the Arabidopsis direction (PLR1 reduces PL to PN,
  PMID 21533842); search loop kept KEGG's written direction. r1 Trp to indole-3-pyruvate (TAA1), auxin, not B6;
  paper extract PMID 30453730 (outside).
- Wrong enzyme: r22 carries EC 1.1.3.12 (not in genome); KEGG puts the same reaction under 1.4.3.5, which has genes.
- Possible wrong: r15, r19, r20 PMP/PM transaminations (EC 2.6.1.54, 2.6.1.30, 2.6.1.31 not in genome); r23, r25, r26,
  r27, r28, r29 bacterial B6 degradation (ECs not in genome or no EC); r34 oxaloacetate to pyruvate with EC 1.1.1.40
  (malic enzyme acts on malate); r2 ACC to ethylene (neighbour). r31 PLP + D-alanine to PMP names Q93ZN9, which is
  LL-diaminopimelate aminotransferase (UniProt), not a B6 enzyme. r30, r32, r33 are dashed copies of solid steps.

Drawing faults: very dense. PNP, PMP and PLP are drawn twice (plastid R8/R9 and unplaced R13/R14 for the same
reactions). "2 H2O" at R28 is drawn as a main molecule, not a side molecule.

## Row 63. Raffinose biosynthesis. Status: ok (no paper)

References: Plant Reactome R-ATH-1119417 Stachyose biosynthesis (galactinol + sucrose to raffinose); KEGG R06214
(galactinol synthase, ath genes). No PathBank entry found.

Counts: reference 2, matched solid 2, matched possible 0, missing 0, wrong solid 0.

- Matched: r1 galactinol synthase, r2 raffinose synthase (both search loop, KEGG and Rhea).

Drawing faults: none.

## Row 64. Creatine biosynthesis. Status: failed (no paper found)

References: KEGG M00047 Creatine pathway (EC 2.1.4.1 glycine amidinotransferase, EC 2.1.1.2 GAMT). Neither EC has an
Arabidopsis gene in KEGG. No PathBank plant entry (hits are human creatine pathways and drug pages).

Counts: reference 0, matched solid 0, matched possible 0, missing 0, wrong solid 0.

- No route in Arabidopsis by KEGG genes; the empty output is not wrong, but the run gives no message saying so.

Drawing faults: no drawing (run failed).

## Row 65. Dihydroxyphenylacetic acid biosynthesis. Status: abstract_only

References: KEGG C00544 (homogentisate = 2,5-dihydroxyphenylacetic acid) and C01161 (3,4-dihydroxyphenylacetate,
DOPAC); Plant Reactome R-ATH-1119506 tyrosine degradation I (Tyr to HPP, HPP to homogentisate). DOPAC-forming ECs
(1.4.3.4, 1.2.1.5, 1.14.14.9) have no Arabidopsis gene. No PathBank entry found.

The name is ambiguous. The run read it as homogentisate (2,5-isomer). Counts below use that reading. If DOPAC
(3,4-isomer) was meant, Arabidopsis has no route in KEGG and r1 is a wrong solid step.

Counts (2,5 reading): reference 2, matched solid 1, matched possible 0, missing 1, wrong solid 0.

- Matched: r1 4-hydroxyphenylpyruvate to homogentisate (HPPD), paper extract PMID 10198110 plus Rhea.
- Missing: L-tyrosine to 4-hydroxyphenylpyruvate (tyrosine aminotransferase, R-ATH-1121376).

Drawing faults: none.

## Row 66. Agmatine biosynthesis. Status: abstract_only

References: Plant Reactome R-ATH-1119447 Putrescine biosynthesis I (arginine to agmatine, ADC) and R-ATH-1119304 /
R-ATH-5096066 (downstream agmatine deiminase, N-carbamoylputrescine amidase, spermidine synthase); KEGG R00566.
EC 4.1.1.17 (ornithine decarboxylase) has no Arabidopsis gene. No PathBank entry found.

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 7 (6 outside).

- Matched: r1 arginine to agmatine (ADC1, ADC2), paper extract with KEGG and Rhea.
- Wrong solid, not in organism: r4 ornithine to putrescine (ODC). Arabidopsis has no ODC gene; the KEGG search loop
  itself held R00670 for that reason, but the paper extract (PMIDs 32754173, 28716421) kept the step stated and
  solid. Its enzyme is O23141, which is ADC2, not an ODC.
- Wrong solid, outside (agmatine use and polyamine branch, real in Arabidopsis): r2 agmatine to putrescine (a lump of
  r10 + r11), r5 arginine to ornithine + urea, r6 putrescine to spermidine + spermine (paper extract); r8 spermidine
  synthase, r10 agmatine deiminase, r11 N-carbamoylputrescine amidase (search loop).
- Possible wrong: r12 agmatinase (EC 3.5.3.11 not in genome); r7 agmatine to putrescine named arginase (wrong
  enzyme); r9 spermine synthase (EC 2.5.1.22 not in KEGG ath).

Drawing faults: none visible.

## Row 67. Tryptamine biosynthesis. Status: ok

References: Plant Reactome R-ATH-1119486 IAA biosynthesis I (L-Trp to tryptamine by aromatic-L-amino-acid
decarboxylase; tryptamine to indole-3-acetaldehyde by amine oxidase). No PathBank entry found.

Counts: reference 1, matched solid 0, matched possible 1, missing 0, wrong solid 23 (23 outside).

- Possible confirmed: r1 tryptophan to tryptamine. This is the named step and it is only dashed. Plant Reactome
  lists it; it could be solid.
- Wrong solid, outside (all from paper extract on melatonin and auxin papers PMIDs 41664302, 36968396, 42812410, plus
  r33 from the search loop paper PMID 35740053): the serotonin and melatonin chain r3, r4, r12, r13, r14, r15, r23;
  serotonin products r5, r6, r7; melatonin breakdown r16, r17, r18, r19, r20, r21, r22, r33; auxin neighbours r24,
  r25, r26, r27; tyrosine to tyramine r31. None of these makes tryptamine; r27 consumes it.
- Wrong enzyme: r27 tryptamine to indole-3-acetaldehyde is given to YUCCA; Plant Reactome gives it to an amine
  oxidase.
- Possible wrong (outside): r2 tryptamine to serotonin, r28, r29 (aromatic aldehyde synthase), r32, r34 and r35
  (ECs 1.4.3.2 and 2.6.1.27 not in genome), r36.

Drawing faults: dense. Tryptamine is drawn three times (cytosol, ER, unplaced). The named step R1 is dashed while
23 off-pathway steps are solid.

## Row 68. Hypoxanthine biosynthesis. Status: failed (no paper found)

References: KEGG map00230 (AMP to IMP, EC 3.5.4.6; IMP to inosine, EC 3.1.3.5; inosine to hypoxanthine, R01770 /
R01863); PubMed PMID 30787180 (in Arabidopsis purine catabolism mainly goes through xanthosine, not inosine and
hypoxanthine). PathBank hit PW012914 AMP Degradation (Hypoxanthine Route) is not a plant entry.

Counts: reference 3, matched solid 0, matched possible 0, missing 3, wrong solid 0.

- Missing: AMP to IMP, IMP to inosine, inosine to hypoxanthine. A KEGG-only fill would have been possible.

Drawing faults: no drawing (run failed).

## Row 69. Lactic acid biosynthesis. Status: abstract_only

References: KEGG map00620 with ath genes (pyruvate to L-lactate EC 1.1.1.27; methylglyoxal to S-D-lactoylglutathione
EC 4.4.1.5; S-D-lactoylglutathione to D-lactate EC 3.1.2.6; methylglyoxal to D-lactate EC 4.2.1.130); PubMed PMID
32688764 (LDH in Arabidopsis hypoxia), PMID 27506242 (D-LDH removes D-lactate). No PathBank plant entry.

Counts: reference 4, matched solid 2, matched possible 0, missing 2, wrong solid 5 (5 outside).

- Matched: r3 pyruvate to lactate (paper extract, KEGG), r7 is the same step (search loop); r6 methylglyoxal to
  D-lactate (glyoxalase III compounds; it also names glyoxalase I and II, so it lumps the two-step route).
- Missing: methylglyoxal to S-D-lactoylglutathione (GLYI) and S-D-lactoylglutathione to D-lactate (GLYII) as steps.
- Wrong solid, outside: r1 glucose-6-phosphate to UDP-glucose, r2 ribose-5-phosphate to erythrose-4-phosphate,
  r5 shikimate to phenylalanine (paper extract PMID 37875012); r8 transketolase (search loop); r14 D-lactate to
  pyruvate (D-LDH, KEGG connect, consumes lactate).
- Possible: r9 DHAP to methylglyoxal (EC 4.2.3.3 not in genome); r13 methylglyoxal to pyruvate (ECs not in genome);
  r10 carries EC 2.7.1.1 (hexokinase) on a pentose step, wrong; r4, r12 outside; r15 TPI is a supply step.

Drawing faults: lactic acid and (S)-lactate are two nodes for one compound (R3 and R7 the same step).

## Row 70. Glutamine biosynthesis. Status: ok

References: Plant Reactome R-ATH-1119293 Glutamine biosynthesis I (GS in cytosol and plastid) and R-ATH-1119443
Ammonia assimilation cycle (Fd-GOGAT, NADH-GOGAT). No PathBank plant entry.

Counts: reference 2, matched solid 2, matched possible 0, missing 0, wrong solid 6 (6 outside).

- Matched: r1 GS (cytosol), r5 GS2 (plastid), paper extract with KEGG and Rhea.
- Extras (recycle a precursor): r2 GOGAT; r9 isocitrate to 2-oxoglutarate (search loop); r12 and r13 split the same
  isocitrate dehydrogenase step, taken from KEGG module M00740 (Methylaspartate cycle, an archaeal module).
- Wrong enzyme: r2 carries EC 1.4.1.13 (NADPH-GOGAT, not in genome); Arabidopsis has Fd-GOGAT and NADH-GOGAT.
- Wrong solid, outside: r6, r7 asparagine synthesis (paper extract PMID 29873769); r14 carbamoyl-phosphate synthase,
  r15 OTC, r16 ASS, r17 ASL (arginine synthesis, KEGG module M00978 Ornithine-ammonia cycle, a bacterial module).
- Possible: r3 glutamine to arginine (lump, outside), r8 copy of r7, r10 copy of GS.

Drawing faults: very wide (4114 px). GS is drawn three times (R1, R5, R10) and glutamate and glutamine appear in
three places.

## Row 71. Methanethiol biosynthesis. Status: abstract_only

References: KEGG R00654 (EC 4.4.1.11, ath gene); PubMed PMID 17030798 (AtMGL makes methanethiol, 2-oxobutanoate and
ammonia from Met; methanethiol goes on to S-methylcysteine, 2-oxobutanoate to Ile), PMID 17169919 (MGL as an
alternative to reverse transsulfuration in Arabidopsis). Plant Reactome R-ATH-1119349 S-methylmethionine cycle.
EC 4.4.1.1 and 4.2.1.22 (reverse transsulfuration) have no Arabidopsis gene. No PathBank entry found.

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 9 (6 outside).

- Matched: r1 Met to methanethiol + 2-oxobutanoate (MGL), paper extract with KEGG and Rhea.
- Wrong solid, not in organism: r9 homocysteine to cystathionine, r10 cystathionine to cysteine (reverse
  transsulfuration; paper extract PMID 17169919 describes it as absent).
- Wrong direction: r17 acetate + cysteine to O-acetylserine + H2S. The real OAS-TL direction is OAS + sulfide to
  cysteine + acetate. KEGG connect turned KEGG's direction (note "the pathway's steps run it the other way";
  `lookup/kegg_link.py` lines 132 to 138 decide the flip from where the step's compounds sit in stated steps).
- Wrong solid, outside: r3 2-oxobutanoate to Ile, r4 to 2-aminobutyrate, r5 and r6 SMM cycle, r8 Met to homocysteine
  (paper extract); r14 serine acetyltransferase (search loop).
- Possible: r2 methanethiol + OAS to S-methylcysteine is supported by PMID 17030798 but is methanethiol use; r11
  (EC 1.4.3.2) and r12 (EC 2.5.1.49) are not in genome; r16 copy; r18 outside.

Drawing faults: none beyond duplicates (2-oxobutanoate to Ile drawn twice, R3 and R16).

## Row 72. Xanthine biosynthesis. Status: ok (no paper, no solid step)

References: PubMed PMID 30787180 (AMP and GMP catabolism converge on xanthosine; NSH1/NSH2 hydrolyse it to
xanthine), PMID 34824243 (XMP phosphatase), PMID 24130159 (guanosine deaminase); Plant Reactome R-ATH-1119407 (IMP to
XMP). EC 3.5.4.3 (guanine deaminase) has no Arabidopsis gene. No PathBank plant entry.

Counts: reference 5, matched solid 0, matched possible 0, missing 5, wrong solid 0.

- Missing: IMP to XMP (IMPDH), XMP to xanthosine (XMPP), GMP to guanosine, guanosine to xanthosine (GSDA), xanthosine
  to xanthine (NSH1/NSH2).
- Possible wrong: r1 guanine to xanthine (guanine deaminase). Arabidopsis deaminates guanosine, not guanine.

Drawing faults: the legend says a dashed step is one "the paper calls unclear or proposed", but this row has no
paper (the step is KEGG only). Same wording on rows 73 and 79.

## Row 73. Methylenebutanedioic acid (itaconate) biosynthesis. Status: ok (no paper, no solid step)

References: KEGG R02243 (cis-aconitate decarboxylase, EC 4.1.1.6, no Arabidopsis gene); PubMed PMID 32945901
(itaconate review: fungal and mammalian production). PathBank PW126408 is a mammalian immunometabolism page.

Counts: reference 0, matched solid 0, matched possible 0, missing 0, wrong solid 0.

- Possible wrong: r1 cis-aconitate to itaconate. No Arabidopsis gene for the enzyme.

Drawing faults: legend wording as row 72.

## Row 74. Bilirubin biosynthesis. Status: ok

References: KEGG ath map00860 (heme to biliverdin by ferredoxin heme oxygenase R11579, EC 1.14.15.20 has genes;
biliverdin reductase EC 1.3.1.24 has none); PubMed PMID 37285441 and PMID 38466577 (in plants bilirubin forms from
biliverdin and NADPH without an enzyme). No PathBank entry found.

Counts: reference 2, matched solid 1, matched possible 1, missing 0, wrong solid 2 (2 outside).

- Matched: r1 heme to biliverdin (paper extract).
- Possible confirmed: r2 biliverdin + NADPH to bilirubin. It could be solid, but its enzyme "biliverdin reductase" is
  wrong for Arabidopsis; the reaction is non-enzymatic per the run's own paper.
- Wrong solid, outside: r3 biliverdin to phytochromobilin (HY2 branch, real but not bilirubin); r5 NAD to NADP(H)
  (paper extract PMID 37285441).
- Possible: r6 copy of r5.

Drawing faults: none. NAD to NADP(H) is drawn twice (R5 faded, R6 dashed).

## Row 75. Spermidine biosynthesis. Status: ok

References: Plant Reactome R-ATH-5096066 Amine and polyamine biosynthesis (ADC, agmatine deiminase,
N-carbamoylputrescine amidase, spermidine synthase), R-ATH-1119343; KEGG M00133 (SAMDC R00178, ath gene). EC 3.5.3.11
(agmatinase) has no Arabidopsis gene. PathBank PW000037 / PW002040 are not plant entries.

Counts: reference 5, matched solid 3, matched possible 0, missing 2, wrong solid 0.

- Matched: r1 ADC, r3 SAM decarboxylase (KEGG module, PlantCyc), r5 spermidine synthase (Plant Reactome, KEGG module).
- Missing: agmatine to N-carbamoylputrescine, N-carbamoylputrescine to putrescine.
- Possible wrong: r2 agmatine to putrescine + urea by agmatinase (from KEGG M00133, the bacterial route); it stands
  in for the two missing steps with the wrong enzyme. r7 is a dashed copy of r5.

Drawing faults: none. R5 and R7 are the same reaction drawn twice (solid and dashed).

## Row 76. Urea biosynthesis. Status: abstract_only

References: KEGG M00029 Urea cycle; Plant Reactome R-ATH-1119289 Arginine degradation and R-ATH-1119495 Citrulline
biosynthesis (arginase, OTC), R-ATH-1119263 Arginine biosynthesis (ASS). In Arabidopsis carbamoyl phosphate comes from
the glutamine enzyme (EC 6.3.5.5 has genes; 6.3.4.16 and 2.7.2.2 do not). UniProt Q66GP9 is NOA1, a GTPase, marked
"dubious" as a NOS. PathBank Urea Cycle hits are not plant entries.

Counts: reference 5, matched solid 4, matched possible 1, missing 0, wrong solid 3 (1 outside).

- Matched: r3 arginine to ornithine + urea (arginase, paper extract and KEGG module); r11 ASS, r12 ASL (KEGG module);
  r13 OTC (search loop). r8 arginine to urea-N is a copy of r3.
- Possible confirmed: r15 glutamine + HCO3- to carbamoyl phosphate (EC 6.3.5.5); it could be solid.
- Wrong solid: r1 arginine to NO + citrulline, given to NOA1, which is not a NOS (paper extract with Rhea); r6 HCO3-
  to HCO3- + OH- is not a reaction (paper extract PMID 39037769). Outside: r5 urea to NH4+ + HCO3- (urease, urea
  breakdown); r9 is the same step.
- Possible wrong: r10 (EC 6.3.4.16) and r14 (EC 2.7.2.2) not in genome; r2 arginine to polyamine outside.

Drawing faults: CO2 and H2O at R6 and R10 are drawn as main molecules; R6 draws HCO3- to HCO3- as a loop; transport
T1 has the label "same place on both sides".

## Row 77. Allantoin biosynthesis. Status: ok

References: KEGG M00546 (xanthine to urate, urate to 5-hydroxyisourate, to OHCU, to S-allantoin); Plant Reactome
R-ATH-1119407 Ureide biosynthesis (XDH, urate oxidase, HIU hydrolase) and R-ATH-1119502 Allantoin degradation
(allantoinase onward). No Arabidopsis PathBank entry (hits are anaerobic allantoin degradation).

Counts: reference 4, matched solid 4, matched possible 0, missing 0, wrong solid 6 (4 outside).

- Matched: r20 xanthine to urate (XDH), r21 urate to 5-hydroxyisourate (UOX), r14 5-hydroxyisourate to OHCU, r15 OHCU
  to allantoin (paper extract). r5 uric acid to S-allantoin is an extra lump of the same chain.
- Wrong enzyme: r20 has EC 1.1.1.2 (an alcohol dehydrogenase) and xanthine-oxidase chemistry (O2 to H2O2, from Rhea
  21132 via the search loop). Plant XDH uses NAD+ (Plant Reactome R-ATH-1121055, EC 1.17.1.4).
- Wrong solid: r3 ureide to xanthine (ureides are products of xanthine, not its source); r7 allantoate to "usable
  nitrogen" (not a compound). Outside (degradation or unrelated, real in Arabidopsis): r1 nitrate to nitrite, r6
  allantoin to allantoate (r10 the same step), r11 superoxide to H2O2, r16 allantoate to ammonium. All paper extract
  (PMIDs 35861030, 42884938, 42924418).
- Possible: r23 OHCU to S-allantoin and r24 5-hydroxyisourate to S-allantoin (KEGG) and r17, r18 (paper) repeat solid
  steps; r2 nitrite to ammonium and r8 arginase are outside.

Drawing faults: none severe. Uric acid, allantoin and 5-hydroxyisourate each appear in several lanes.

## Row 78. Melibiose biosynthesis. Status: ok (no paper)

References: KEGG map00052 R02410 (raffinose to melibiose + fructose, EC 3.2.1.26, ath genes) and R05549
(manninotriose to melibiose + galactose, EC 3.2.1.22, ath genes). No PathBank entry found.

Counts: reference 2, matched solid 1, matched possible 0, missing 1, wrong solid 0.

- Matched: r1 raffinose to melibiose + fructose (search loop, KEGG).
- Missing: manninotriose to melibiose (alpha-galactosidase), KEGG only.

Drawing faults: none.

## Row 79. Lotaustralin biosynthesis. Status: ok (no paper, no solid step)

References: KEGG R10037, R11597, R11640 (map00460); PubMed PMID 10636899, 21045121 (cassava CYP79D, CYP71E7) and
15122013 (Lotus japonicus). EC 2.4.1.63 and 1.14.14.41 (and the CYP79D EC) have no Arabidopsis gene. No PathBank
entry found.

Counts: reference 0, matched solid 0, matched possible 0, missing 0, wrong solid 0.

- Possible wrong: r1 2-hydroxy-2-methylbutanenitrile + UDP-glucose to lotaustralin. Real in cassava and Lotus, not
  in Arabidopsis.

Drawing faults: legend wording as row 72.

## Row 80. Riboflavine biosynthesis. Status: abstract_only

References: KEGG M00125 (plants and bacteria, GTP to riboflavin to FMN to FAD); Plant Reactome R-ATH-1119379 Flavin
biosynthesis; PubMed PMID 23150645 (PyrD deaminates, then PyrR reduces), PMID 27490826 (PyrP1 phosphatase). PathBank
Riboflavin Metabolism hits are not plant entries.

Counts: reference 9, matched solid 8, matched possible 0, missing 1, wrong solid 3 (2 outside).

- Matched: r12 GTP cyclohydrolase II (r5 and r15 the same step), r14 deaminase, r17 phosphatase (r9 and r10 lump it
  through to riboflavin), r13 DHBP synthase (r6 the same), r18 lumazine synthase, r19 riboflavin synthase (search
  loop); r11 riboflavin kinase, r7 FAD synthetase (paper extract).
- Missing: 5-amino-6-(5-phosphoribosylamino)uracil to 5-amino-6-(5-phosphoribitylamino)uracil (PyrR) in the forward
  direction.
- Wrong direction: r16 runs that reductase backwards (ribityl to ribosyl, NADP+ to NADPH). The search loop kept
  KEGG R03458's written direction.
- Wrong enzyme: r15 carries EC 2.7.7.2 (FAD synthetase) on the GTP cyclohydrolase reaction; r18 carries EC 2.5.1.9
  (riboflavin synthase) on the lumazine synthase reaction (EC 2.5.1.78). Source of these ECs unclear.
- Wrong solid, outside: r3 FAD to FMN and r8 FAD + PPi to FMN (flavin breakdown or reverse FAD synthetase, paper
  extract PMID 43053686).
- Extra: r4 FMN to riboflavin (FMN hydrolase) recycles riboflavin.
- Possible: r20 is a dashed copy of r9.

Drawing faults: "4 H2O", "2 Orthophosphate" and "H2O" at R12 and R18 are drawn as main molecules. Riboflavin is drawn
four times.

---

## Where the wrong solid steps come from

Source = the first rule that made the step solid (`src.py`): a stated step by its paper quote, a filled step by its
database rule. Counts are over the 66 wrong solid steps and the 41 matched solid steps.

| source | wrong solid | of which true errors | rows (wrong) | matched solid | rows (matched) |
|---|---|---|---|---|---|
| paper extract | 52 | 7 | 62, 66, 67, 69, 70, 71, 74, 76, 77, 80 | 20 | 62, 65, 66, 69, 70, 71, 74, 76, 77, 80 |
| search loop (KEGG or Rhea hit, or loop paper) | 8 | 2 | 62, 66, 67, 69, 71, 80 | 16 | 61, 62, 63, 76, 78, 80 |
| KEGG module | 4 | 0 | 70 | 4 | 75, 76 |
| KEGG connect (join two compounds already present) | 2 | 1 | 69, 71 | 0 | |
| Plant Reactome | 0 | 0 | | 1 | 75 |
| PlantCyc, Rhea alone, other KEGG promote rules | 0 | 0 | | 0 | |

Examples:
- Paper extract, outside: row 67 takes 19 serotonin and melatonin steps from melatonin papers into a tryptamine row;
  row 66 takes the whole polyamine branch into an agmatine row; row 69 takes UDP-glucose, pentose and shikimate steps.
- Paper extract, true errors: row 66 r4 ODC (no Arabidopsis gene; the gene check held the KEGG hit but not the stated
  step); row 71 r9, r10 reverse transsulfuration (absent in plants); row 76 r1 NOS given to NOA1 and r6 a non-reaction;
  row 77 r3 ureide to xanthine and r7 "usable nitrogen".
- Search loop: row 62 r24 and row 80 r16 keep KEGG's written direction against the cell's direction; row 66 r8, r10,
  r11 and row 69 r8 are real reactions outside the pathway.
- KEGG module: row 70 fills arginine synthesis from M00978 (Ornithine-ammonia cycle) into a glutamine row, and
  M00740 (archaeal Methylaspartate cycle) supplies r12, r13.
- KEGG connect: row 71 r17 is flipped to the wrong direction; row 69 r14 adds lactate breakdown.

## Totals

| row | name | status | reference | matched solid | matched possible | missing | wrong solid (outside) |
|---|---|---|---|---|---|---|---|
| 61 | Galactinol | ok | 1 | 1 | 0 | 0 | 0 (0) |
| 62 | Pyridoxamine 5'-phosphate | abstract_only | 12 | 10 | 0 | 2 | 2 (1) |
| 63 | Raffinose | ok | 2 | 2 | 0 | 0 | 0 (0) |
| 64 | Creatine | failed | 0 | 0 | 0 | 0 | 0 (0) |
| 65 | Dihydroxyphenylacetic acid | abstract_only | 2 | 1 | 0 | 1 | 0 (0) |
| 66 | Agmatine | abstract_only | 1 | 1 | 0 | 0 | 7 (6) |
| 67 | Tryptamine | ok | 1 | 0 | 1 | 0 | 23 (23) |
| 68 | Hypoxanthine | failed | 3 | 0 | 0 | 3 | 0 (0) |
| 69 | Lactic acid | abstract_only | 4 | 2 | 0 | 2 | 5 (5) |
| 70 | Glutamine | ok | 2 | 2 | 0 | 0 | 6 (6) |
| 71 | Methanethiol | abstract_only | 1 | 1 | 0 | 0 | 9 (6) |
| 72 | Xanthine | ok | 5 | 0 | 0 | 5 | 0 (0) |
| 73 | Methylenebutanedioic acid | ok | 0 | 0 | 0 | 0 | 0 (0) |
| 74 | Bilirubin | ok | 2 | 1 | 1 | 0 | 2 (2) |
| 75 | Spermidine | ok | 5 | 3 | 0 | 2 | 0 (0) |
| 76 | Urea | abstract_only | 5 | 4 | 1 | 0 | 3 (1) |
| 77 | Allantoin | ok | 4 | 4 | 0 | 0 | 6 (4) |
| 78 | Melibiose | ok | 2 | 1 | 0 | 1 | 0 (0) |
| 79 | Lotaustralin | ok | 0 | 0 | 0 | 0 | 0 (0) |
| 80 | Riboflavine | abstract_only | 9 | 8 | 0 | 1 | 3 (2) |
| | **total** | | **61** | **41** | **3** | **17** | **66 (56)** |

Possible steps that are wrong for Arabidopsis (organism or enzyme) also appear in rows 62, 66, 67, 69, 71, 72, 73,
75, 76, 79. Rows 73 and 79 output a pathway Arabidopsis does not have, and row 64 is the same case with no output.

## The three most common causes of wrong or missing steps

1. Paper extraction makes every step of the paper solid, not only the steps that make the named compound. Downstream
   use of the product, side branches and unrelated pathways in the same paper become stated steps. 45 of the 66 wrong
   solid steps. Rows 62, 66, 67, 69, 70, 71, 74, 76, 77, 80 (worst: 67, 66, 71, 69).
2. Thin or no source for the organism's own route, and generic KEGG fills in its place. Failed rows with no paper
   (64, 68), rows that hold only a KEGG guess (72 guanine deaminase instead of the guanosine and xanthosine route,
   75 agmatinase instead of agmatine deiminase and N-carbamoylputrescine amidase), missed core steps (62 de novo
   PDX1/PDX2, 69 glyoxalase I and II, 65 tyrosine aminotransferase, 78), bacterial or archaeal KEGG modules used for a
   plant (70 M00978 and M00740), and pathways Arabidopsis lacks offered as possible (73, 79). Rows 62, 64, 65, 68, 69,
   70, 72, 73, 75, 78, 79.
3. Database fills that get direction or enzyme wrong: KEGG's written direction kept (62 r24, 80 r16) or turned the
   wrong way (71 r17); wrong ECs attached (77 r20 EC 1.1.1.2, 80 r15 EC 2.7.7.2, 80 r18 EC 2.5.1.9, 70 r2 EC
   1.4.1.13); wrong UniProt enzymes (66 r4 ADC2 as ODC, 76 r1 NOA1 as NOS, 62 r31 DAP aminotransferase); and the
   organism gene check holding a KEGG hit without demoting the stated step it supports (66 r4). Rows 62, 66, 70, 71,
   76, 77, 80.
