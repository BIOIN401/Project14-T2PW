# plant05: rows 81 to 100 of slim-1to100-v2, compared with online references

Runs: `C:/t/vis-runs/slim-1to100-v2/runs`. All 20 rows are Arabidopsis thaliana. Drawings are in
`C:/t/slimfetch/cmp/plant05/png/` (row 97 failed and has no drawing). Helper output in this folder:
`compact.txt` (solid and possible lists), `dump_all.txt` (every step with enzymes and evidence ids), `src_all.tsv`
(source of every solid step), `verdicts.tsv` (my verdict per solid step), `ecchk.txt` (steps whose EC has no
Arabidopsis gene in KEGG), `ref/` (KEGG entries and reaction lists, KEGG ath EC list, Plant Reactome step lists
`pr_all.txt`, PubMed abstracts `abs_*.txt` and searches, PathBank find output `pb_find.txt`). Scripts copied from
plant04: `dump.py`, `compact.py`, `src.py`, `ecchk.py`, `rx.py`, `kegg.py`, `pr.py`, `prlist.py`, `pm.py`, `ev.py`,
`tally.py`, `tally2.py`.

How I counted (same rules as plant01 to plant04):
- A reference step is matched by its main compounds. Duplicates in the output count once. A lump that covers several
  reference steps counts as one match; the other steps inside it count as missing and are named.
- An upstream KEGG module that only supplies the precursor (de novo IMP M00048, de novo UMP M00051, de novo PLP
  M00916) counts as one reference step.
- "Wrong solid" = a solid step that is not part of making the named compound, runs the wrong way, has wrong chemistry,
  or is absent from Arabidopsis. Split in the counts: "outside" = a real Arabidopsis reaction outside the named
  pathway (downstream use, side branch, other pathway from the same paper); the rest are true errors. Real feeder or
  salvage steps are "extras", not wrong.
- "EC not in genome" = the EC is missing from KEGG `link/enzyme/ath` (`ref/ec_ath.txt`).
- PathBank: `pb_steps.py find` was run once per row name (`ref/pb_find.txt`). Every hit is a human, bacterial or drug
  pathway (for example PW000151 Nicotinate and Nicotinamide Metabolism, PW000143 Inositol Metabolism, PW000159
  Galactose Metabolism, PW002074 Guanine and Guanosine Salvage, PW000027 Homocysteine Degradation). No hit at all for
  pyridoxamine, glutamyl-cysteine, oxopropanal, prostaglandin E2. So "no PathBank entry found" holds for every row.
  PathBank, SMPDB and MetaCyc web pages were not tried (403 by rule).
- Plant Reactome ContentService was read for Arabidopsis (taxon 3702). Its nucleotide coverage is thin (only Ureide
  biosynthesis and PRPP), so the purine and pyrimidine rows rest on KEGG ath00230/ath00240 and Witte lab papers.

Purine reference used for rows 81, 86, 88, 89 and 95 (Arabidopsis): AMP to IMP (AMPD), IMP to XMP (IMPDH), XMP to
xanthosine (XMPP, PMID 34824243), XMP to GMP, GMP to guanosine (phosphatase), guanosine to xanthosine (GSDA, PMID
24130159), xanthosine to xanthine (NSH1/NSH2, PMID 30787180), xanthine to urate (XDH), then the ureide steps of
KEGG M00546 and Plant Reactome R-ATH-1119407 / R-ATH-1119502. Arabidopsis has no guanine deaminase (PMID 24130159;
EC 3.5.4.3 not in genome), no purine nucleoside phosphorylase (EC 2.4.2.1 not in genome), no adenosine deaminase
(EC 3.5.4.4 not in genome) and no guanosine kinase (PNK1 does not use guanosine, PMID 36342213).

---

## Row 81. Inosine biosynthesis. Status: ok

References: KEGG ath00230 (R01126 IMP to inosine, EC 3.1.3.5 has ath genes; EC 3.5.4.6 AMPD has genes; EC 3.5.4.4
ADA has none), KEGG M00048 (de novo IMP), PMIDs 30787180, 34824243, 36342213. No PathBank entry found.

Counts: reference 3, matched solid 2, matched possible 0, missing 1, wrong solid 18 (4 true, 14 outside).

- Matched: r5 AMP to IMP (paper extract), r21 IMP to inosine (search loop, KEGG R01126).
- Missing: de novo IMP synthesis (M00048).
- Wrong solid, true: r11 guanosine to GMP by "guanosine kinase" (no such enzyme in Arabidopsis; paper extract PMID
  34824243, a stated neighbour step); r18 guanine to xanthine (no guanine deaminase; paper extract PMID 34665969 plus
  Rhea); r16 cytosine to uracil and r17 adenine to hypoxanthine as free-base deaminations (EC 3.5.4.1 and 3.5.4.2 not
  in genome; the EndoV paper PMID 34665969 is about deaminated bases inside RNA, the extract turned them into free
  base reactions).
- Wrong solid, outside: r1, r2, r4 tRNA m1G37/m1I37 methylation (TRM5 paper); r3 and r24 tRNA-Ala A37 to I37 (real,
  but inosine inside tRNA, not free inosine); r19 adenine in RNA to hypoxanthine; r6 IMP to XMP, r8 XMP to xanthosine,
  r10 guanosine to xanthosine, r13 xanthosine to xanthine, r14 xanthine to urate, r15 urate to glyoxylate (a lump of
  the whole ureide route), r23 hypoxanthine to xanthine (catabolism); r28 AMP to adenosine (KEGG module; adenosine
  cannot become inosine in Arabidopsis).
- Extra: r12 guanine to GMP (HGPRT salvage, real).
- Possible wrong: r20 adenosine to inosine (ADA, EC 3.5.4.4 not in genome); r27 inosine to hypoxanthine by PNP
  (EC 2.4.2.1 not in genome); r26 carries EC 3.2.2.1/3.2.2.2 (not in genome; NSH1 is the real enzyme). Possible
  outside: r7, r9, r25, r29.

Drawing faults: "TRNA" is drawn as a compartment box holding r20 (a molecule used as a place). Otherwise readable.

## Row 82. Retinal biosynthesis. Status: abstract_only

References: KEGG ath00906 and Plant Reactome R-ATH-1119449 (Carotenoid biosynthesis); PMID 39117340 (retinal is an
apocarotenoid from beta-carotene in Arabidopsis roots), PMID 34446443 (retinal binding, TIL lipocalin). The plant
enzyme that cuts beta-carotene to retinal is not named in these; animal BCO1 (EC 1.13.11.63) has no ath gene.
No PathBank entry found (PW122336 is 11-cis-3-hydroxyretinal in insects).

Counts: reference 11, matched solid 9, matched possible 0, missing 2, wrong solid 5 (1 true, 4 outside).

- Matched: r15, r16 GGPP to prephytoene-PP to phytoene (PSY); r17, r18 phytoene to phytofluene to zeta-carotene
  (PDS); r19, r20 zeta-carotene to neurosporene to lycopene (ZDS); r21, r22 lycopene to gamma- to beta-carotene
  (LCYB), all search loop (KEGG); r7 beta-carotene to retinal (paper extract, but on the broken node, see below).
  r2 and r3 are paper lumps of the same PSY and PDS steps.
- Missing: zeta-carotene isomerase Z-ISO (EC 5.2.1.12) and prolycopene isomerase CRTISO (EC 5.2.1.13); both have ath
  genes.
- Wrong solid, true: r4 "?-carotene to ?-carotene", a self loop on one node c5. Cause: the extract model emitted
  control characters for zeta and beta (seen in `llm/PMID_39117340_1.json`), `t2pw_slim/llm/schema.py` line 35 turns
  them into U+FFFD, so zeta-carotene and beta-carotene got the same name and were merged into c5. r3, r5 and r7 hang
  on that merged node, so the paper's beta-carotene is not joined to the filled beta-carotene (c12).
- Wrong solid, outside: r1 indole-3-pyruvate to IAA (YUCCA, auxin); r5 beta-carotene to beta-cyclocitral; r6
  carotenoids to anchorene; r8 alpha-carotene to lutein (side branch).
- Possible: r9 and r14 beta-carotene to retinal match the reference reaction but name animal BCO1 (wrong species);
  r10 BCO2 cleavage (animal); r12 and r13 apo-10'-carotenal to retinol and to retinoic acid (wrong chemistry for a
  dioxygenase); r11 apo-10'-carotenal to retinal (animal BCO1); r23 phytoene to beta-carotene (lump).

Drawing faults: labels show a replacement glyph in "?-carotene" and "?-Cyclocitral"; R4 draws an arrow from the node
back to itself.

## Row 83. Hydroxypropionate biosynthesis. Status: ok (no paper; nothing solid)

References: Plant Reactome R-ATH-1119445 (propionyl-CoA to acrylyl-CoA to 3-hydroxypropionyl-CoA); PMID 17580301
(Arabidopsis peroxisomes turn propionate into 3-hydroxypropionate by a modified beta-oxidation; CHY1 not needed);
KEGG ath00640. No PathBank entry found (PW727511 is the bacterial 3-hydroxypropionate bi-cycle).

Counts: reference 4, matched solid 0, matched possible 0, missing 4, wrong solid 0.

- Missing: propionate to propionyl-CoA, propionyl-CoA to acrylyl-CoA, acrylyl-CoA to 3-hydroxypropionyl-CoA,
  3-hydroxypropionyl-CoA to 3-hydroxypropionate (hydrolysis).
- Possible wrong: r1 3-hydroxypropionyl-CoA + AMP + PPi to 3-hydroxypropionate + ATP + CoA (KEGG R09286, archaeal
  ligase EC 6.2.1.36 run backwards; EC not in genome).

Drawing faults: none.

## Row 84. Myo-inositol biosynthesis. Status: abstract_only

References: Plant Reactome R-ATH-1119378 (G6P to Ins3P, MIPS); KEGG ath00562 R01187 (Ins3P to myo-inositol,
EC 3.1.3.25 has genes); PMID 20960216 (Arabidopsis IMPase family). No PathBank entry found (hits are human/yeast).

Counts: reference 2, matched solid 2, matched possible 0, missing 0, wrong solid 9 (0 true, 9 outside).

- Matched: r1, r14, r16 G6P to Ins3P (paper extract; r16 from Plant Reactome); r2, r15 Ins3P to myo-inositol.
- Wrong solid, outside: r4 to r12 phytate and 5-PP-InsP5 synthesis by ITPK1/IPK1 (downstream, PMID 41230847).
  r10 and r11 (Ins1P or Ins4P straight to InsP5) are multi-step lumps.
- Extras: r19 Ins1P to inositol, r20 and r25 Ins4P to inositol, r21 PI to Ins1P + DAG (real recycling).
- Possible: r13 glucose to G6P names yeast hexokinase (wrong species); r23 PI synthase carries EC 5.5.1.1 (wrong EC;
  PIS is 2.7.8.11); r3 and r22 outside or duplicate.

Drawing faults: none.

## Row 85. Nicotinamide biosynthesis. Status: abstract_only

References: KEGG ath00760, KEGG M00115, Plant Reactome R-ATH-1119384 (NAD biosynthesis from aspartate). Reference
steps: Asp to iminoaspartate, + DHAP to quinolinate, quinolinate to NaMN, NaMN to NaAD, NaAD to NAD, NAD to NAM
(sirtuin/PARP), NAD to NMN, NMN to NR, NR to NAM, NMN to NAD, NAM to NA, NA to NaMN. No PathBank entry found
(PW000151 and copies are human/animal).

Counts: reference 12, matched solid 9, matched possible 3, missing 0, wrong solid 5 (1 true, 4 outside).

- Matched solid: r1 NAM to NA, r2 NA to NaMN, r3/r9 NaMN to NaAD, r4 NaAD to NAD, r10/r57 NMN to NAD (paper and
  search loop); r28/r29 sirtuin NAD to NAM, r21 NMN to NR, r19 NR to NAM (KEGG on_route); r53 NAD to NMN (search loop).
- Matched possible (could be solid): r16 aspartate oxidase, r26 quinolinate synthase, r25 QPT (all ECs have ath genes).
- Wrong solid, true: r60 glutamate to P5C with EC 1.2.1.88. KEGG R00707 is the P5C dehydrogenase, which oxidizes P5C
  to glutamate; the "kegg-connect" orient note turned KEGG's direction to fit the pathway. Plants make P5C via P5CS.
- Wrong solid, outside: r5 NA to NaOG, r6 NA to NaNG, r7 NA to trigonelline (real NA conjugation); r11 P5C to proline
  (from the P5CR paper PMID 42531612; also carries EC 1.5.1.12, which is not P5CR).
- Possible wrong (EC not in genome or not plant): r14 (6.3.1.5), r30, r33 (NAADP, 2.4.99.20), r35 (2.1.1.1), r36,
  r37 (NAMPT 2.4.2.12), r39, r41/r42 (PNP), r43, r44 (NRK 2.7.1.22), r45/r46 (nicotine, tobacco), r47 to r52
  (bacterial nicotinate degradation), r31/r32/r55/r56. Unrelated possibles: r17, r34, r61 to r66.

Drawing faults: notice says 46 of 66 possible steps are not drawn (by design). T3 is a transport with the same place
on both sides.

## Row 86. Guanosine biosynthesis. Status: abstract_only

References: KEGG ath00230 (R01227 GMP to guanosine, EC 3.1.3.5), KEGG M00048, PMIDs 34824243, 24130159, 36342213.
Reference steps: de novo IMP, IMP to XMP, XMP to GMP, GMP to guanosine. No PathBank entry found.

Counts: reference 4, matched solid 1, matched possible 0, missing 3, wrong solid 7 (2 true, 5 outside).

- Matched: r12 GMP to guanosine (search loop, KEGG).
- Missing: de novo IMP, IMP to XMP (IMPDH), XMP to GMP (GMPS).
- Wrong solid, true: r1 guanosine to guanine by PNP (EC 2.4.2.1 not in genome) and r2 guanine to xanthine (guanine
  deaminase, EC 3.5.4.3 not in genome); both paper extract PMID 38022696 (a GSDA structure paper) plus Rhea.
- Wrong solid, outside: r3, r4 guanosine to xanthosine, r5 xanthosine to xanthine (catabolism); r6 inosine to IMP
  (PNK1 salvage); r13 IMP to inosine.
- Possible wrong: r14 IMP to GMP by GMP reductase (EC 1.7.1.7 not in genome); r17 guanosine to GMP (EC 2.7.1.73 not in
  genome; PNK1 does not phosphorylate guanosine). r15, r16 GDP/GTP to GMP (common sense, doubtful). r7 to r11 PNK1
  kinase steps are real but outside (r9 to r11 duplicate r6 to r8).

Drawing faults: none.

## Row 87. Uridine biosynthesis. Status: abstract_only

References: KEGG ath00240 (R00963 UMP to uridine, R00511 CMP to cytidine, R01878 cytidine to uridine; EC 3.1.3.5 and
3.5.4.5 have genes), KEGG M00051 (de novo UMP), PMID 38865437 (Arabidopsis UMP kinases). No PathBank entry found.

Counts: reference 4, matched solid 2, matched possible 0, missing 2, wrong solid 9 (1 true, 8 outside).

- Matched: r18 UMP to uridine (search loop), r19 cytidine to uridine (kegg-connect).
- Missing: de novo UMP (M00051), CMP to cytidine.
- Wrong solid, true: r1 uridine to pseudouridine (pseudouridylation acts on uridine inside RNA, not free uridine;
  paper extract PMID 41925145, a snoRNP paper).
- Wrong solid, outside: r3, r4, r7 UMP to UDP, r5 CMP to CDP, r6 dCMP to dCDP (UMK paper); r2 sucrose synthase,
  r8 SPS (sucrose papers); r20 UDP-glucose to UMP + G1P (kegg-connect; enzyme named "CTP diphosphohydrolase", wrong).
- Extras: r13 cytidine to CMP, r17 uridine to UMP (salvage kinases, real).
- Possible: r9 to r16 common-sense NDP/NTP hydrolysis steps, outside; r10 carries EC 2.7.4.4 (not in genome; plant
  UMP kinase is 2.7.4.22).

Drawing faults: none beyond density.

## Row 88. Uric acid biosynthesis. Status: abstract_only

References: purine reference above; Plant Reactome R-ATH-1119407; KEGG M00546. Reference steps: AMP to IMP, IMP to
XMP, XMP to xanthosine, GMP to guanosine, guanosine to xanthosine, xanthosine to xanthine, xanthine to urate.
No PathBank entry found (PW126341 is a human effects page).

Counts: reference 7, matched solid 3, matched possible 1, missing 3, wrong solid 6 (1 true, 5 outside).

- Matched solid: r3 xanthine to urate, r14 guanosine to xanthosine, r16 xanthosine to xanthine (paper extract).
- Matched possible: r15 XMP to xanthosine (confirmed by PMID 34824243; could be solid).
- Missing: AMP to IMP, IMP to XMP, GMP to guanosine.
- Wrong solid, true: r25 xanthine + NADH to hypoxanthine. KEGG R01768 runs hypoxanthine to xanthine (an oxidation);
  the kegg-connect orient note turned it.
- Wrong solid, outside: r4 and r11 urate to 5-hydroxyisourate (downstream; they also carry superoxide CHEBI:18421 as
  co-substrate, marked as added from Rhea, while RHEA:21368 uses O2), r10 urate to allantoin (lump), r19 superoxide
  dismutation, r20 AMP to adenosine (KEGG search loop).
- Possible wrong: r8 guanine + adenosine to hypoxanthine (nonsense chemistry); r22 PNP, r23 ADA, r24 guanine
  deaminase (absent in Arabidopsis); r26 XMP + PPi to xanthine + PRPP (salvage run backwards); r1/r2 carry EC 1.2.3.2
  (not in genome). r1 and r9 hypoxanthine to xanthine are real but minor. Downstream possibles r5 to r7, r13, r21,
  r27 to r29 are outside.

Drawing faults: two separate compartment bands "Perixosome" (typo, holds r4 and the urate transport T1) and
"Peroxisome" (holds r10, r11).

## Row 89. Xanthosine biosynthesis. Status: ok

References: purine reference above (PMIDs 34824243, 30787180, 24130159). Reference steps: AMP to IMP, IMP to XMP,
XMP to xanthosine, GMP to guanosine, guanosine to xanthosine. No PathBank entry found.

Counts: reference 5, matched solid 4, matched possible 1, missing 0, wrong solid 13 (4 true, 9 outside).

- Matched solid: r11 AMP to IMP, r12 IMP to XMP, r14 XMP to xanthosine, r16 guanosine to xanthosine (paper extract).
- Matched possible: r25 GMP to guanosine (could be solid). r8 duplicates r14.
- Wrong solid, true: r10 guanine to xanthine (no guanine deaminase); r22 guanosine + Pi to guanine by PNP (absent);
  r5 xanthosine to "nucleic acids" and r6 inosine to "nucleic acids" (no such reaction; nucleosides are not
  incorporated directly). All paper extract (PMIDs 21599668, 38022696).
- Wrong solid, outside: r1 uridine to uracil, r2 inosine to hypoxanthine, r3/r19 xanthosine to xanthine, r4 uridine
  to uridylates, r9 hypoxanthine to xanthine, r20 xanthine to urate, r21 urate to glyoxylate (lump), r26 AMP to
  adenosine (KEGG module).
- Extra: r18 guanine to GMP (HGPRT).
- Possible wrong: r17 guanosine to GMP (no guanosine kinase), r28 XMP + PPi to xanthine + PRPP (backwards), r23
  inosine + GMP transphosphorylation (no plant evidence). r13, r24, r27 outside.

Drawing faults: none.

## Row 90. Galactose biosynthesis. Status: abstract_only

References: KEGG ath00052, KEGG M00549 and M00632, Plant Reactome R-ATH-1119452 (Galactose degradation II: UGE,
galactokinase, SUS), PMID 12419184 (UDP-galactose made by UGE in Arabidopsis). Reference steps: G1P to UDP-Glc,
UDP-Glc to UDP-Gal, Gal to Gal1P, Gal1P to UDP-Gal, G6P/G1P interconversion, raffinose to Gal + sucrose, galactinol
to Gal + inositol, galactan to Gal. No PathBank entry found (hits are human Leloir pages).

Counts: reference 8, matched solid 7, matched possible 1, missing 0, wrong solid 10 (3 true, 7 outside).

- Matched solid: r1/r6 UGE (paper, KEGG on_route), r5 UGPase, r7 Gal1P to UDP-Gal (USP; also lists EC 2.7.7.10, not in
  genome), r10 PGM (kegg-grow), r12 raffinose, r14 galactan, r16 galactinol hydrolysis (KEGG on_route).
- Matched possible: r35 galactokinase (KEGG has no ath gene for 2.7.1.6, but Plant Reactome lists it; could be solid).
- Wrong solid, true (KEGG on_route, organism-blind): r18 lactose to Glc + Gal (no lactose in plants), r22 melibiitol
  to sorbitol + Gal, r17 epimelibiose to mannose + Gal (not plant metabolites).
- Wrong solid, outside: r2, r3, r4 UDP-Gal into xyloglucan, AGII, MGDG (downstream); r11 melibiose, r13
  galactosylglycerol, r28 manninotriose hydrolysis (doubtful in Arabidopsis); r19 hexokinase.
- Extras: r9 GALT-type exchange, r15 galactinol synthase, r26 stachyose hydrolysis, r29 mutarotation.
- Possible: 40 KEGG imports; 23 have no ath gene (lactose, tagatose, galactitol, galactonate routes from bacteria).

Drawing faults: notice says 40 of 62 possible steps are not drawn (by design). Otherwise readable.

## Row 91. Pyridoxamine biosynthesis. Status: abstract_only

References: Plant Reactome R-ATH-1119534 (PL/PM kinase, PMP oxidase), KEGG ath00750 (R00277 PMP to PLP EC 1.4.3.5,
pyridoxamine kinase 2.7.1.35, PMP phosphatase 3.1.3.74 have genes), KEGG M00916 (de novo PLP), PMID 17224143
(Arabidopsis PDX3 oxidase). Reference steps: de novo PLP, PLP to PMP (transamination), PMP to PM, PM to PMP,
PMP to PLP. PathBank: no match for pyridoxamine.

Counts: reference 5, matched solid 3, matched possible 0, missing 2, wrong solid 2 (2 true, 0 outside).

- Matched: r8 PMP to PM, r4 PM to PMP (search loop), r2 PMP to PLP (paper extract).
- Missing: de novo PLP (PDX1/PDX2), PLP to PMP.
- Wrong solid, true: r1 PMP to PNP (no such reaction; paper extract PMID 27018849); r5 PMP to PNP with EC 1.4.3.5
  (search loop attached KEGG R00277, whose product is PLP, to the paper's PMP to PNP pair and kept PNP).
- Extra: r3 PNP to PLP (real salvage).
- Possible wrong: r6 and r7 transaminations name PNP as product where KEGG R01147 and R01580 give PLP (same swap);
  r7 EC 2.6.1.21 not in genome. r9 duplicates r3.

Drawing faults: none.

## Row 92. FAD biosynthesis. Status: abstract_only

References: KEGG M00125 and ath00740, Plant Reactome R-ATH-1119379 (Flavin biosynthesis). Reference steps: GTP
cyclohydrolase II, deaminase, reductase, dephosphorylation, DHBP synthase, lumazine synthase, riboflavin synthase,
riboflavin kinase, FAD synthetase. No PathBank entry found (hits are drug pages).

Counts: reference 9, matched solid 9, matched possible 0, missing 0, wrong solid 0.

- Matched: r13/r15 GTP to DARPP and r14 Ru5P to DHBP (search loop); r3 deaminase, r4 reductase, r5 dephosphorylation
  (PyrP1 and PyrP2), r6/r16 lumazine synthase, r7 riboflavin synthase, r8 riboflavin to FMN (bifunctional
  AtFMN/FHy), r2/r10/r11 FMN to FAD (paper extract plus Rhea).
- Extras: r9 FMN to riboflavin, r12 FAD to FMN (NUDX23), both real.
- Possible: r17 riboflavin synthase duplicates r7 (matched).

Drawing faults: none. (ABA "activates" links come from the riboflavin paper and are drawn as regulation.)

## Row 93. Glutamyl-cysteine biosynthesis. Status: abstract_only

References: KEGG M00118 (R00894, EC 6.3.2.2 has ath genes), Plant Reactome R-ATH-1119483. No PathBank entry found
(no match).

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 1 (0 true, 1 outside).

- Matched: r3 glutamate + cysteine to gamma-glutamylcysteine (search loop, KEGG and Rhea).
- Wrong solid, outside: r4 gamma-glutamylcysteine + glycine to glutathione (downstream).
- Possible: r1 duplicates r4, r2 glutathione to phytochelatins (outside, real).
- Note: the paper (PMID 35202731) is about a Vicia sativa enzyme expressed in Arabidopsis; the GSH1 step was filled
  from KEGG, not from the paper.

Drawing faults: none.

## Row 94. Selenomethionine biosynthesis. Status: ok (no paper; nothing solid)

References: KEGG ath00450 (R04929 ATPS, R04941 CBL, R09365 MS have ath genes), PMID 29751098 (selenium follows the
sulfur assimilation route in plants), PMID 9531508 (Arabidopsis CGS uses O-phosphohomoserine). Reference steps:
selenate to APSe, APSe to selenite, selenite to selenide, selenide + OAS to SeCys, SeCys + OPH to
Se-cystathionine, Se-cystathionine to Se-homocysteine, Se-homocysteine to SeMet. No PathBank entry found
(drug pages only).

Counts: reference 7, matched solid 0, matched possible 1, missing 6, wrong solid 0.

- Matched possible: r1 SeCys to SeMet (common sense lump of CGS, CBL and MS).
- Missing: the four assimilation steps and two of the three steps inside the lump.

Drawing faults: none.

## Row 95. Allantoic acid biosynthesis. Status: abstract_only

References: KEGG M00546, Plant Reactome R-ATH-1119407 and R-ATH-1119502, PMID 23940254 (Arabidopsis allantoinase,
AAH, UGlyAH, UAH). Reference steps: xanthine to urate, urate to 5-HIU, 5-HIU to OHCU, OHCU to S-allantoin, S-allantoin
to allantoate. No PathBank entry found (PW002050 is bacterial anaerobic allantoin degradation).

Counts: reference 5, matched solid 3, matched possible 0, missing 2, wrong solid 10 (3 true, 7 outside).

- Matched: r1 xanthine to urate, r2/r16 urate to allantoin (lump of urate oxidase, HIUH and allantoin synthase),
  r3/r17 allantoin to allantoate (paper extract). r17 carries EC 3.5.2.1 (barbiturase); allantoinase is 3.5.2.5.
- Missing: 5-HIU to OHCU and OHCU to S-allantoin (only inside the lump; possibles r29 and r30 show 5-HIU but r30
  still lumps the last two).
- Wrong solid, true: r13 "purine catabolism" to allantoin + allantoate (a process used as a compound); r14 ureide to
  xanthine (runs backwards and "ureide" is a class); r18 allantoate to "usable nitrogen". All paper extract.
- Wrong solid, outside: r4 allantoate to ureidoglycine, r5 ureidoglycine to ureidoglycolate, r6/r7 ureidoglycolate to
  hydroxyglycine to glyoxylate (downstream catabolism); r11, r12 nitrate to nitrite to ammonium; r19 arginase.
- Possible wrong: r22 ureidoglycolate to hydroxyglycine + urea (EC 3.5.3.3 not in genome, wrong chemistry for UAH);
  r23 and r26 carry ECs not in genome; r25 arginase with EC 3.2.1.1 (alpha-amylase, wrong EC).

Drawing faults: T2 (allantoin transport by AtUPS) has the same place on both sides.

## Row 96. Citrulline biosynthesis. Status: abstract_only

References: KEGG ath00220, M00028 (acetyl cycle to ornithine), M00844 (R01398 OTC); Plant Reactome R-ATH-1119495
(Citrulline biosynthesis: P5CS kinase and reductase, OAT, arginase, OTC), R-ATH-1119263 (Arginine biosynthesis).
Reference steps: CPS, OTC, NAGS, NAGK, NAGPR, NAOAT, NAOGAcT, glutamate 5-kinase, GSA dehydrogenase, OAT, arginase.
No PathBank entry found (human citrullinemia pages).

Counts: reference 11, matched solid 7, matched possible 0, missing 4, wrong solid 15 (2 true, 13 outside).

- Matched: r2/r30/r32 CPS (paper, search loop), r17/r28 OTC, r7 glutamate to ornithine (lump of the acetyl cycle with
  NAGS and NAGK), r25 glutamate 5-kinase, r26 GSA dehydrogenase, r27 OAT, r5/r24 arginase (Plant Reactome).
- Missing: NAGK, NAGPR, NAOAT, NAOGAcT as separate steps (only inside the r7 lump).
- Wrong solid, true: r22 arginine to citrulline + NO by "nitric oxide synthase" Q66GP9 (that UniProt entry is
  AtNOA1, a GTPase; plants have no NOS, EC 1.14.13.39 not in genome; paper extract from PMID 23572879, a general
  S-nitrosylation review, and PMID 30650113); r8 ornithine + arginine to putrescine + spermine + spermidine (a lump
  of several pathways as one reaction; paper extract).
- Wrong solid, outside: r3, r4, r34 ASS and ASL (arginine), r6 urease, r9, r10, r11, r12, r14 ornithine, P5C and
  proline interconversions, r15 glycine cleavage, r19 arginine decarboxylase, r29 OAT in the catabolic direction,
  r35 aspartate aminotransferase.
- Extras: r16 and r31 glutamine synthetase, r23 glutaminase (Plant Reactome; EC 3.5.1.2 has no ath gene, doubtful).
- Possible wrong: r36 NOS, r37 (2.1.4.1, animal), r38 ornithine decarboxylase (Arabidopsis lacks ODC), r39, r45
  (ECs not in genome).

Drawing faults: in the plastid band the P5C node sits on R2's substrate line, so it reads as a CPS substrate, and
glutamine is not drawn at R2. R30 shows ADP twice ("2 ADP" and "2 Adenosine 5'-diphosphate", two unmerged compounds).
Notice says 12 of 42 possible steps are not drawn.

## Row 97. Oxo-2-pyrrolidinecarboxylic acid (5-oxoproline) biosynthesis. Status: failed

The run found no paper and produced no steps or drawing.

References: Plant Reactome R-ATH-1119342 (Gamma-glutamyl cycle, OXP1), PMID 18768907 (5-oxoproline comes from GSH
via gamma-glutamyl cyclotransferase, removed by OXP1), PMID 25716890 (ChaC/GGCT2 enzymes cut GSH to 5-oxoproline +
Cys-Gly). No PathBank entry found (5-oxoprolinuria pages are human).

Counts: reference 1, matched solid 0, matched possible 0, missing 1, wrong solid 0.

- Missing: glutathione to 5-oxoproline + Cys-Gly (GGCT2;1 to 2;3). Papers on this exist (above), so "no paper found"
  is a search failure: the row name is a systematic name that a PubMed search does not match.

Drawing faults: no drawing.

## Row 98. Homocysteine biosynthesis. Status: ok

References: Plant Reactome R-ATH-1119400 (homoserine kinase, cystathionine beta-lyase), KEGG M00017 and ath00270
(EC 2.7.1.39 and 4.4.1.13 have ath genes; 2.3.1.31 and 2.5.1.49 do not), PMID 9531508 (Arabidopsis CGS uses
O-phosphohomoserine), PMID 10562426 (Arabidopsis HSK). Reference steps: homoserine to OPH, OPH + Cys to
cystathionine, cystathionine to homocysteine, SAH to homocysteine (EC 3.13.2.1 has genes). No PathBank entry found
(human homocysteine pages).

Counts: reference 4, matched solid 0, matched possible 0, missing 4, wrong solid 1 (1 true, 0 outside).

- Wrong solid, true: r1 homoserine + acetyl-CoA to O-acetylhomoserine (Plant Reactome R-ATH-1119450, projected from
  rice; enzyme named after rice locus LOC_Os02g47780; EC 2.3.1.31 has no ath gene; Arabidopsis uses OPH).
- Missing: all four reference steps.
- Possible wrong: r2 duplicates r1; r3 O-acetylhomoserine sulfhydrylase (EC 2.5.1.49 not in genome); r4 acetyl-CoA
  synthetase (outside).

Drawing faults: none. The enzyme label shows a rice locus for an Arabidopsis pathway.

## Row 99. Oxopropanal (methylglyoxal) biosynthesis. Status: ok (no paper; nothing solid)

References: PMID 18533364 and 29545071 (methylglyoxal forms in plants as a glycolysis by-product, from triose
phosphates, enzymatically and non-enzymatically); KEGG R01016 (EC 4.2.3.3, methylglyoxal synthase, no ath gene).
No PathBank entry found (only bacterial degradation pages).

Counts: reference 1, matched solid 0, matched possible 1, missing 0, wrong solid 0.

- Matched possible: r1 DHAP to methylglyoxal. The reaction fits the plant route, but the enzyme named (methylglyoxal
  synthase) is bacterial.

Drawing faults: none.

## Row 100. Prostaglandin E2 biosynthesis. Status: ok

References: KEGG ath00590 (Arabidopsis has no cyclooxygenase; EC 1.14.99.1 has no ath gene, so PGH2 is never made;
EC 5.3.99.3 is listed only for a homolog). PMID 412847 (soybean lipoxygenase makes a PGF-like product from
arachidonate in vitro, not PGE2 in a plant). No PathBank entry found (no match).

Counts: reference 0, matched solid 0, matched possible 0, missing 0, wrong solid 1 (1 true, 0 outside).

- Wrong solid, true: r1 PGH2 to PGE2 (search loop, KEGG R02265 and Rhea). Its substrate has no source in Arabidopsis.

Drawing faults: none.

---

## Where the wrong solid steps come from

Source is read from each step's status and evidence notes (`src.py`, `src_all.tsv`), joined with `verdicts.tsv`
(`tally.py`, `tally2.py`). 112 wrong solid steps: 26 true errors, 86 outside.

True errors (26):

| source | count | rows | examples |
|---|---|---|---|
| paper extract | 18 | 81, 82, 86, 87, 89, 91, 95, 96 | 81 r11/r16/r17/r18, 86 r1 PNP and r2 guanine deaminase, 89 r5/r6 "nucleic acids", 91 r1 PMP to PNP, 95 r13/r14/r18, 96 r22 NOS, r8 polyamine lump, 82 r4 merged-name self loop |
| KEGG on_route | 3 | 90 | lactose, melibiitol, epimelibiose hydrolysis |
| KEGG connect (orient note) | 2 | 85, 88 | 85 r60 glutamate to P5C by P5C dehydrogenase, 88 r25 xanthine to hypoxanthine by XDH |
| search loop | 2 | 91, 100 | 91 r5 KEGG R00277 with PLP swapped for PNP, 100 r1 PGH2 to PGE2 |
| database fill (Plant Reactome) | 1 | 98 | O-acetylhomoserine step projected from rice |

Outside (86): paper extract 71 (rows 81, 82, 84 to 90, 95, 96), search loop 8 (81, 86, 88, 93, 96), KEGG on_route 3
(90), KEGG module 2 (81, 89 AMP to adenosine), KEGG connect 1 (87 r20), KEGG grow 1 (90 r19).

Matched solid steps by source (counting duplicates): paper extract 41, search loop 22, KEGG on_route 10, Plant
Reactome 6, KEGG connect 1, KEGG grow 1. Extras (real feeders or salvage): search loop 7, paper extract 6, KEGG
on_route 3, Plant Reactome 1, KEGG grow 1.

Other faults that are not counted as wrong steps: wrong EC labels (95 r17 3.5.2.1, 85 r11 1.5.1.12, 84 r23 5.5.1.1,
95 r25 3.2.1.1, 87 r10 2.7.4.4), wrong enzyme name (87 r20 "CTP diphosphohydrolase"), superoxide in place of O2 in
urate oxidase (88 r4/r11), two compartments from a typo (88 "Perixosome"), duplicate ADP compound (96 r30).

---

## Totals

| row | name | status | reference | matched solid | matched possible | missing | wrong solid (true / outside) |
|---|---|---|---|---|---|---|---|
| 81 | Inosine | ok | 3 | 2 | 0 | 1 | 18 (4 / 14) |
| 82 | Retinal | abstract_only | 11 | 9 | 0 | 2 | 5 (1 / 4) |
| 83 | Hydroxypropionate | ok | 4 | 0 | 0 | 4 | 0 |
| 84 | Myo-inositol | abstract_only | 2 | 2 | 0 | 0 | 9 (0 / 9) |
| 85 | Nicotinamide | abstract_only | 12 | 9 | 3 | 0 | 5 (1 / 4) |
| 86 | Guanosine | abstract_only | 4 | 1 | 0 | 3 | 7 (2 / 5) |
| 87 | Uridine | abstract_only | 4 | 2 | 0 | 2 | 9 (1 / 8) |
| 88 | Uric acid | abstract_only | 7 | 3 | 1 | 3 | 6 (1 / 5) |
| 89 | Xanthosine | ok | 5 | 4 | 1 | 0 | 13 (4 / 9) |
| 90 | Galactose | abstract_only | 8 | 7 | 1 | 0 | 10 (3 / 7) |
| 91 | Pyridoxamine | abstract_only | 5 | 3 | 0 | 2 | 2 (2 / 0) |
| 92 | FAD | abstract_only | 9 | 9 | 0 | 0 | 0 |
| 93 | Glutamyl-cysteine | abstract_only | 1 | 1 | 0 | 0 | 1 (0 / 1) |
| 94 | Selenomethionine | ok | 7 | 0 | 1 | 6 | 0 |
| 95 | Allantoic acid | abstract_only | 5 | 3 | 0 | 2 | 10 (3 / 7) |
| 96 | Citrulline | abstract_only | 11 | 7 | 0 | 4 | 15 (2 / 13) |
| 97 | 5-Oxoproline | failed | 1 | 0 | 0 | 1 | 0 |
| 98 | Homocysteine | ok | 4 | 0 | 0 | 4 | 1 (1 / 0) |
| 99 | Oxopropanal | ok | 1 | 0 | 1 | 0 | 0 |
| 100 | Prostaglandin E2 | ok | 0 | 0 | 0 | 0 | 1 (1 / 0) |
| | **total** | | **104** | **62** | **8** | **34** | **112 (26 / 86)** |

Three most common causes of wrong or missing steps:

1. The paper extract keeps every reaction a paper mentions, with no check that it makes the named compound or exists
   in Arabidopsis. This gives 71 outside steps (catabolism downstream of the product, tRNA chemistry, phytate,
   sucrose, urea cycle) and 18 true errors, many of them textbook routes that Arabidopsis lacks (PNP, guanine
   deaminase, guanosine kinase, NOS) or non-reactions ("nucleic acids", "usable nitrogen", "purine catabolism").
   Rows 81, 84, 86, 87, 89, 95, 96.
2. Upstream supply routes are not added, so the first committed steps are missing: de novo IMP (81, 86), IMPDH and
   GMPS (86, 88), de novo UMP (87), de novo PLP (91), the acetyl cycle (96), selenium assimilation (94), the
   O-phosphohomoserine route (98), the propionyl-CoA route (83), the carotenoid isomerases (82), and the 5-oxoproline
   paper search (97). Rows 81, 82, 83, 86, 87, 88, 91, 94, 96, 97, 98.
3. KEGG and database fills that ignore direction or organism: the kegg-connect orient note reverses irreversible
   oxidations (85 r60, 88 r25); KEGG on_route and the search loop import reactions with no Arabidopsis gene or no
   plant substrate (90 lactose/melibiitol/epimelibiose, 100 PGE2, about 60 bacterial or animal possibles in 85 and
   90); the search loop pins a KEGG reaction onto the paper's wrong compound pair (91 r5, r6, r7); Plant Reactome
   rice projections are taken as Arabidopsis (98). Rows 85, 88, 90, 91, 98, 100.
