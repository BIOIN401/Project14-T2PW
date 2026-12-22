# Model test: gemma-4-31b-it vs claude-sonnet-5.5 on 8 plant rows (code eba30c46)

Runs: gemma `C:/t/fast/base12/runs/g_<n>/`, sonnet `C:/t/fast/model10/runs/g_<n>/`. All rows are Arabidopsis thaliana.
Helpers in this folder: `dump.py` (diff of solid steps by compound identity), `solid.py` (all solid steps of both runs),
`papers.py` (kept papers), `out_<n>.txt` (dump output), `ref/` (pages fetched for this check).

## How I counted

- A step is "only in one run" when no solid step in the other run has the same main compounds (cofactors, water,
  H+, O2, CO2, NH3, ATP/ADP, NAD(P)(H), Pi, PPi ignored; names and synonyms merged by hand). `vs_base.txt` lists many
  steps as appeared or vanished that are only renames (for example `L-galactose-1-P` vs `L-galactose 1-P`,
  `Trp` vs `tryptophan`); those are not counted.
- Copies of the same chemistry inside one run count once (ids joined with `/`).
- A paper lump (A -> C over several enzymes) counts as its own step when the other run has no step from A to C.
- Labels: right = in that pathway in that organism (alternative routes of the same product count as right);
  outside = real in that organism but another pathway; wrong = wrong chemistry, wrong direction or wrong organism.
  "not judged" = no readable source settles it.
- Sources: KEGG REST modules and ath maps (`C:/t/slimfetch/cmp/plant0*/ref/`, including `ec_ath.txt` = KEGG
  `link/enzyme/ath`), Plant Reactome (cached lists in `plant02/ref/pr_ath*.txt`, plus `ref/pr_ascorbate.txt`), Rhea
  REST for EC numbers, and the earlier verdicts in `C:/t/slimfetch/cmp/plant01/RESULT.md` and `plant03/RESULT.md`
  (same rows, run on ce01af6b with gemma).
- st = stated (paper extract), fi = filled (database). The source in brackets is from the step's evidence.

---

## Row 2. Ascorbate biosynthesis

Papers kept. gemma: 11127999, 18824398, 36694959. sonnet: 33793952, 11127999, 40794740.

References: KEGG M00114 (PMI, PMM, GMP, GME, GGP, GPP, L-GalDH, GLDH); ath00053 (GulLO EC 1.1.3.8, MDHAR 1.6.5.4,
DHAR 1.8.5.1, AO 1.10.3.3, APX all with ath genes); Plant Reactome R-ATH-1119410 (starts with "Conversion of G6P to
F6P"); KEGG R00646 (ascorbate to threonate + oxalate, map00053, enzyme not characterised).

gemma only:
- r4 st, D-glucose to ascorbate (lump, PMID 18824398). right (lump of the whole route).
- r63 fi, ascorbate + O2 to dehydroascorbate, AO EC 1.10.3.3 (search loop R00068). outside (ascorbate oxidation).

sonnet only:
- r1 st, Glc-6-P to Fru-6-P (PMID 33793952). right (first step of Plant Reactome R-ATH-1119410).
- r71 fi, L-gulono-1,4-lactone to ascorbate, EC 1.1.3.8 (search loop R10053; possible in gemma). right (gulose
  branch; GulLO genes in ath00053).
- r11 st, monodehydroascorbate to ascorbate by MDHAR (PMIDs 33793952, 40794740). outside (ascorbate recycling).
- r13 st, dehydroascorbate to ascorbate (PMID 33793952), EC 1.10.3.3 attached from R00068. outside (recycling);
  the EC is ascorbate oxidase, which runs the other way.
- r14 st, ascorbate + dehydroascorbate to oxalate + threonate + tartrate (PMID 33793952). outside (breakdown, R00646).

Both runs keep MDHAR written backwards (gemma r64, sonnet r10), R00647 written backwards, APX and DHAR.

## Row 5. Arginine biosynthesis

Papers kept. gemma: 16122935, 26909083, 26284079. sonnet: 16122935, 26909083, 19901538.

References: KEGG M00028, M00844, ath00220; Plant Reactome R-ATH-1119263; ec_ath (no gene for ODC 4.1.1.17);
earlier verdict plant01 row 5.

gemma only:
- r8 st, N-acetylglutamyl phosphate to N-acetylornithine (lump NAGPR + NAOAT, PMID 26909083). right (lump).
- r13 st, putrescine to spermidine (SPDS). outside (polyamines).
- r14 st, spermidine to spermine (SPMS). outside.
- r17 st, glutamate to proline. outside (proline synthesis).
- r30 st, arginase (possible in sonnet). outside (arginine breakdown).
- r32 st, ornithine + 2-oxoglutarate to GSA/P5C (OAT). outside.
- r33 st, GSA/P5C to glutamate. outside (catabolic).
- r34 st, glutamate dehydrogenase (possible in sonnet). outside.
- r35 st, arginine to agmatine, ADC (possible in sonnet). outside (polyamines).
- r36 st, agmatine to putrescine (lump). outside.
- r38 st, putrescine to spermine (lump). outside.
  (r13 to r38: PMIDs 26909083 and 26284079.)
- r85 fi, acetyl-CoA synthetase (KEGG connect R00235; possible in sonnet). outside.
- r51 fi, N-acetylglutamate semialdehyde to N-acetylglutamyl phosphate (R03443 in KEGG written order). wrong
  (direction; earlier verdict flags the same step).

sonnet only:
- r12 st, ornithine to glutamate, EC 2.6.1.13 (lump OAT + P5CDH, PMID 26909083). outside.
- r30 fi, N-acetylornithine + 2-oxoglutarate to N-acetylglutamate semialdehyde + glutamate (R02283, KEGG written
  order). wrong (direction; the forward step r47 is also present).

Both runs keep ODC (ornithine to putrescine; no ath gene), GAD, putrescine to GABA, ornithine to proline, urease,
N-acetylcitrulline deacetylase.

## Row 9. Serine biosynthesis

Papers kept. gemma: 30034403, 11354602, 28011718 (+39450589 from the KEGG frame). sonnet: 30034403, 30515188,
11354602 (+34032263 from the KEGG frame).

References: KEGG M00020, ath00260; Plant Reactome R-ATH-1119312 photorespiration (SGAT serine + glyoxylate, GGAT
glyoxylate + Glu to Gly, HPR hydroxypyruvate to glycerate); KEGG R00585 (Ser + pyruvate <=> hydroxypyruvate + Ala,
EC 2.6.1.51 in ath); earlier verdict plant01 row 9.

gemma only:
- r25 st, 3-PGA to serine (lump, PMID 28011718). right (lump).
- r14 st, serine + glyoxylate to glycine + hydroxypyruvate (possible in sonnet). outside (photorespiration
  direction, consumes serine).
- r15 st, hydroxypyruvate to glycerate. outside (photorespiration).
- r16 st, NH3 to glutamine. outside (N reassimilation).
- r17 st, glutamine to glutamate (GOGAT half). outside.
- r22 st, 2-oxosuccinamate to oxaloacetate. outside (asparagine breakdown).
  (r14 to r22: PMID 28011718.)
- r73 fi, glutamate dehydrogenase (search loop; EC 1.4.1.2 has no ath gene, ath GDH is 1.4.1.3). outside.
- r75 fi, alanine aminotransferase (search loop). outside.
- r81 fi, enolase (search loop). outside (glycolysis).
- r102 fi, PEPCK (KEGG connect). outside (gluconeogenesis).
- r26 fi, glycine + 2-oxoglutarate to glyoxylate + Glu (R00372). wrong (direction; Plant Reactome R-ATH-8987511 runs
  glyoxylate to glycine).
- r76 fi, NADH-GOGAT written Glu to Gln + 2-oxoglutarate (search loop R00093). wrong (direction).
- r77 fi, Fd-GOGAT written the same way (search loop R00021). wrong (direction).
- r79 fi, L-homoserine + H2O to threonine + Pi (search loop R01466). wrong (chemistry; the substrate of R01466 is
  O-phospho-L-homoserine).

sonnet only:
- r7 st, PLP + Glu to PMP + 2-oxoglutarate; r8 st, PMP + 3-PHP to PLP + phosphoserine (PMID 30034403). right
  (PSAT half-reactions; they repeat the full PSAT step r2).
- r17 st, glycerate to hydroxypyruvate (PMID 30515188; possible in gemma). right (glycerate route to serine; the
  earlier verdict says this step could be solid).
- r18 st, hydroxypyruvate + alanine to serine (PMID 30515188). right (R00585, EC 2.6.1.51 in ath).
- r12 st, 2-phosphoglycolate to glyoxylate (lump). outside (photorespiration).
- r19 st, 2-oxoglutarate to glutamate (GOGAT half). outside.
- r65 fi, GAP to 3-PGA by GAPN (KEGG connect; possible in gemma). outside (glycolysis).
- r66 fi, cysteine desulfurase (KEGG connect; possible in gemma). outside.
- r72 fi, phosphoglycolate phosphatase (possible in gemma). outside (photorespiration).
- r9 st, phosphoserine + PLP to 3-PHP + PMP (PMID 30034403). wrong (direction; PSAT half-reaction run backwards).

Both runs keep 3-PGA to glycerate with glycerate kinase EC, D-serine, sarcosine, threonine aldolase and deaminase,
the homoserine branch, tryptophan synthase and the glycine cleavage sub-steps.

## Row 20. Tryptophan biosynthesis

Papers kept. gemma: 41681602 (+37659723 from the KEGG frame). sonnet: 29682508 (+37111910 from the KEGG frame).

References: KEGG M00023 (chorismate to Trp, complete in ath), M00022 (shikimate pathway, `ref/M00022.txt`), ath00400;
ec_ath (no gene for prephenate dehydrogenase 1.3.1.12 or phenylacetaldehyde synthase 4.1.1.109; ath has arogenate
dehydrogenase 1.3.1.78); Rhea 55532 is EC 4.1.1.109; earlier verdict plant01 row 20 (auxin and camalexin steps are
downstream of Trp; IPyA to Trp is backwards).

gemma only:
- r2 st, anthranilate to CdRP (lump PAT + PAI). right (lump).
- r4 st, IGP to Trp (lump TSA + TSB). right (lump).
- r9 st, IAM to IAA. outside (auxin).
- r11/r35 st + fi, IAOx to IAN (possible in sonnet). outside.
- r12/r32 st + fi, IAN to IAA, nitrilase (r32 possible in sonnet). outside.
- r13 st, IAN to IAM. outside.
- r14 st, IAOx to IAA (lump). outside.
- r17 st, indole glucosinolate to IAN. outside.
- r18 st, IAN to GS-IAN; r19 st, GS-IAN to camalexin. outside (camalexin), counted as 2.
- r8 st, IPyA to Trp. wrong (direction).
  (All gemma paper steps: PMID 41681602.)

sonnet only (all paper steps from the review PMID 29682508):
- Shikimate pathway, outside (M00022, upstream of chorismate): r4 DAHPS, r5 DHQS, r6 DHQ dehydratase, r7 SDH,
  r8 shikimate kinase, r10 chorismate synthase, r78 fi EPSPS. 7 steps.
- Phe and Tyr branch, outside: r11 chorismate mutase, r12 prephenate to phenylpyruvate, r85 fi phenylpyruvate to Phe.
- Tyr breakdown and tocopherol entry, outside: r14 TAT, r15 HPPD, r16 homogentisate to fumarylacetoacetate,
  r17 FAH, r87 fi HGO, r88 fi MAAI.
- r18 st PAL. outside (phenylpropanoids).
- r80 fi PSP, r81 fi PGDH. outside (serine synthesis).
- r9 st, shikimate + PEP to EPSP. wrong (chemistry; EPSPS uses shikimate 3-phosphate, as in r78).
- r13 st, chorismate to 4-hydroxyphenylpyruvate. wrong (organism; needs prephenate dehydrogenase 1.3.1.12, no ath
  gene).
- r20 st, Phe to phenylacetaldehyde (RHEA:55532, EC 4.1.1.109). wrong (organism; no ath gene for 4.1.1.109).
- r82 fi, phosphoserine + 2-oxoglutarate to 3-PHP + Glu (R04173 written order). wrong (direction).
- r84 fi, Trp + GAP to IGP + Ser (R02722 written order). wrong (direction).

Both runs keep Trp to IPyA (two forms), YUC, Trp to IAOx, IAOx to indole glucosinolate, Trp to tryptamine.

## Row 43. Glutathione biosynthesis

Papers kept. gemma: 42781382, 22507191, 30919132. sonnet: 30919132, 22507191 (+35352464 KEGG frame, +35932489
agent).

References: KEGG M00118 (GSH1, GSH2); Plant Reactome R-ATH-1119483; ec_ath (1.11.1.27, 2.3.2.15, 2.3.2.2 present);
earlier verdict plant03 row 43.

gemma only (all PMID 42781382):
- r1/r2 st, O2 to superoxide. outside (ROS, unrelated per earlier verdict).
- r3 st, superoxide dismutation. outside.
- r10 st, GSH + xenobiotics to conjugates. outside (detoxification).
- r11 st, aldoximes + GSH to thiohydroximates. outside (glucosinolate synthesis).
- r12 st, glucosinolates to sulfated aglucones. outside (myrosinase).
- r15 st, GSH + H2O to Glu + Cys-Gly (GGT; possible in sonnet). outside (GSH breakdown).

sonnet only:
- r25 fi, GSH + ROOH to GSSG + ROH (R12578, EC 1.11.1.27). outside.
- r55 fi, phytochelatin synthase (R03956, EC 2.3.2.15). outside.

Both runs keep glutathione reductase written backwards (gemma r4, sonnet r4), DHAR, GPX, GGCT and the R-S-glutathione
breakdown pair.

## Row 51. Cadaverine biosynthesis

Papers kept. gemma: 31364191, 27446107, 30035374. sonnet: 31364191, 30035374, 23887488.

References: KEGG R00462 (EC 4.1.1.18, no ath gene); ec_ath (no gene for 4.1.1.17, 2.1.1.53, 2.5.1.44, 2.5.1.45,
1.2.1.19); Rhea 15037 = EC 2.1.1.53, Rhea 18645 = EC 2.5.1.44; earlier verdict plant03 row 51 (cadaverine use steps;
quinolizidine alkaloids are legume, not ath).

gemma only:
- r7 st, cadaverine to N-acetylcadaverine (possible in sonnet). outside (cadaverine use).
- r10 st, piperideine to alkaloid-like metabolites (possible in sonnet). outside.
- r14 st, cadaverine + phenolics to conjugates. outside.
- r15/r24 st + fi, cadaverine to aminopropylcadaverine (r24 search loop R08359). outside.
- r16 st, cadaverine to bis(aminopropyl)cadaverine. outside.
- r4 st, ornithine to putrescine, ODC (PMID 31364191; possible in sonnet). wrong (organism; no ath ODC).
- r18 st, 5-aminopentanal to quinolizidine alkaloids (PMID 27446107). wrong (organism).

sonnet only (all PMID 31364191):
- r11 st, putrescine to N-methylputrescine (PMT, EC 2.1.1.53). wrong (organism; no ath gene).
- r12 st, 2 putrescine to homospermidine (RHEA:18645, EC 2.5.1.44, bacterial HSS). wrong (organism; no ath gene for
  2.5.1.44 or 2.5.1.45).
- r6 st, 4-aminobutanal to GABA (EC 1.2.1.19). not judged (no ath gene for 1.2.1.19 in KEGG, but ath may file this
  activity under another EC; Plant Reactome search was down).

Both runs keep lysine to cadaverine, cadaverine to 5-aminopentanal to piperideine, and the Pip and NHP branch.

## Row 58. Spermine biosynthesis

Papers kept. gemma: 42360390, 42989511, 37717914. sonnet: 42985385, 42802508, 26757733 (+42808128 from the gap
search).

References: Plant Reactome R-ATH-1119447 and R-ATH-1119304 (ADC R-ATH-1120984, agmatine deiminase R-ATH-1120291,
N-carbamoylputrescine amidase R-ATH-1121100), R-ATH-1119343 (SPDS), R-ATH-1119317 (SPMS); ec_ath (1.5.3.14,
1.5.3.17, 2.5.1.79, 3.5.3.1, 2.5.1.6, 3.2.2.16, 1.11.1.6, 1.15.1.1 present; 4.1.1.17 absent); earlier verdict
plant03 row 58 (acetylation by NATA1 and NATA2 is breakdown and conjugation).

gemma only:
- r3 st, spermidine to thermospermine (ACL5). outside.
- r5 st, thermospermine to spermidine (PAO back-conversion). outside.
- r9 st, spermidine to putrescine (PAO back-conversion). outside.
- r12, r13, r14, r15, r16 st, acetylation of putrescine, spermidine, spermine, ornithine, 1,3-diaminopropane
  (PMID 42989511). outside, 5 steps.
- r25 fi, spermidine to 1,3-diaminopropane + 4-aminobutanal (search loop R01914, EC 1.5.3.14; possible in sonnet).
  outside (terminal breakdown).

sonnet only:
- r1 st, arginine to agmatine (ADC). right.
- r2 st, agmatine to N-carbamoylputrescine (ADI). right.
- r3 st, N-carbamoylputrescine to putrescine (NLP1). right.
  (r1 to r3: PMID 42985385. The earlier verdict listed r2 and r3 as missing steps.)
- r11 st, spermidine + spermine to putrescine + spermidine (two back-conversions merged). outside.
- r12 st, superoxide dismutation. outside.
- r15, r16, r17 st, spermine, spermidine + spermine, and "polyamines" to H2O2 (PMID 42802508). outside, 3 steps.
- r22 fi, arginase, forward. outside.
- r24 fi, SAM synthetase. outside (SAM supply).
- r25 fi, MTA nucleosidase. outside (methionine salvage).
- r26 fi, catalase. outside.

Both runs keep ODC (ornithine to putrescine; no ath gene), SAMDC, SPDS and SPMS.

## Row 60. Hydroxyacetic acid (glycolate) biosynthesis

Papers kept. gemma: 40307224, 38861076, 40934316. sonnet: 34977450, 40307224, 38861076 (+42483764 agent).

References: Plant Reactome R-ATH-1119312 Photorespiration (cached list); KEGG R01334, R00465 (GLYR); KEGG has no
reaction of hydroxypyruvate + H2O2, glyoxylate + H2O2 to formate, or formate + H2O2 (`ref/kegg_link_rxn_*.txt`);
Rhea 45824 (serine to ethanolamine) has no EC; earlier verdict plant03 row 60.

gemma only:
- r6 st, succinic semialdehyde to GHB (PMID 40307224). outside (GLYR1 side activity, GABA shunt).
- r30 fi, oxaloacetate to pyruvate, EC 1.1.1.40 (KEGG connect). outside.
- r12 st, o-dianisidine + H2O2 (PMID 38861076; possible in sonnet). wrong (assay chemistry, not metabolism).
- r14 st, glycolate to acetyl-CoA (PMID 40934316, engineered cycle). wrong (organism; not native).
- r27 fi, 3-PGA to RuBP with Rubisco EC (KEGG connect, direction turned). wrong (direction).
- r29 fi, pyruvate to PEP with pyruvate kinase EC (KEGG connect). wrong (direction).

sonnet only:
- r3 st, catalase. outside.
- r4 st, glyoxylate to glycine. outside (photorespiration).
- r5/r24/r29 st + fi, glycine to serine (GDC + SHMT). outside.
- r6/r19 st, serine + glyoxylate to hydroxypyruvate + glycine (SGAT). outside.
- r25/r32/r37 st + fi, serine to glycine (SHMT). outside (one-carbon metabolism).
- r30 fi, glutamine synthetase. outside.
- r35 fi, enolase; r42 fi, phosphoglycerate mutase. outside (glycolysis), 2 steps.
- r38, r39, r40 fi, MTHFD, MTHFC, FTHFS (written to formate). outside (one-carbon metabolism), 3 steps.
- r31 fi, Fd-GOGAT written Glu to Gln + 2-oxoglutarate (Rhea fill). wrong (direction).
- r8 st, glyoxylate + H2O2 to formate + CO2; r9 st, hydroxypyruvate + H2O2 to glycolate + CO2; r10 st, formate +
  H2O2 to CO2 (PMID 34977450). not judged (non-enzymatic; no KEGG or Plant Reactome entry).
- r12 st, serine to ethanolamine (Rhea 45824, no EC). not judged.

Both runs keep Rubisco oxygenation, phosphoglycolate phosphatase, GOX, GLYR, HPR, TPI, PEPC and GAPN written backwards.

---

## Tables

Counts are distinct solid steps found in one run only (or solid there and possible in the other).

| row | gemma right | gemma outside | gemma wrong | sonnet right | sonnet outside | sonnet wrong | sonnet not judged |
|---|---|---|---|---|---|---|---|
| 2 ascorbate | 1 | 1 | 0 | 2 | 3 | 0 | 0 |
| 5 arginine | 1 | 11 | 1 | 0 | 1 | 1 | 0 |
| 9 serine | 1 | 9 | 4 | 4 | 5 | 1 | 0 |
| 20 tryptophan | 2 | 8 | 1 | 0 | 19 | 5 | 0 |
| 43 glutathione | 0 | 6 | 0 | 0 | 2 | 0 | 0 |
| 51 cadaverine | 0 | 5 | 2 | 0 | 0 | 2 | 1 |
| 58 spermine | 0 | 9 | 0 | 3 | 9 | 0 | 0 |
| 60 glycolate | 0 | 2 | 4 | 0 | 11 | 1 | 4 |
| **total** | **5** | **51** | **12** | **9** | **50** | **10** | **5** |

By source (st = paper extract, fi = database fill):

| | right st/fi | outside st/fi | wrong st/fi | not judged st/fi |
|---|---|---|---|---|
| gemma only | 5 / 0 | 43 / 8 | 5 / 7 | 0 / 0 |
| sonnet only | 8 / 1 | 29 / 21 | 6 / 4 | 5 / 0 |

Wrong paper steps. gemma: row 20 r8, row 51 r4 and r18, row 60 r12 and r14. sonnet: row 9 r9, row 20 r9, r13, r20,
row 51 r11 and r12.

Verdict: the stronger model does not cut wrong paper steps (5 with gemma, 6 with sonnet, one more); it does cut
off-pathway paper steps (outside plus wrong) from 48 to 35, plus 5 not judged, and it costs no right steps (right
steps rise from 5 to 9). Off-pathway database fills rise (8 to 21 outside), mostly in row 20 and row 60, where
sonnet picked a broad review (PMID 29682508) and a photorespiration paper (PMID 34977450).

Caveats: one run per model; Stage 1 is not repeatable at temperature 0, so a single pair can differ by chance. Paper
choice differs in 7 of 8 rows, so most of the change comes from which papers were kept, not from extraction alone.
