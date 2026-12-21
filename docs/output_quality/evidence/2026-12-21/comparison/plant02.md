# plant02: rows 21 to 40 of slim-1to100-v2, compared with online references

Runs: `C:/t/vis-runs/slim-1to100-v2/runs`. Drawings rendered to `C:/t/slimfetch/cmp/plant02/png/`.
Helper output in this folder: `dump_all.txt` (every step with enzymes and evidence ids), `compact.txt` (solid and
possible lists), `src_all.tsv` (source of every solid step), `ref/` (KEGG pages and modules, KEGG organism EC
lists for ath, osa, mdm, cmo, sly, Plant Reactome step lists `pr_*.txt`, PubMed abstracts, PathBank find output).
Scripts: `dump.py`, `compact.py`, `ecchk.py` (copied from plant01), `pr.py` (Plant Reactome), `pm.py` (PubMed),
`src.py` (source of solid steps).

How I counted (same rules as plant01):
- A reference step is matched by its main compounds. Duplicates in the output count once. A hidden summary step
  (`summary_of` set, not drawn, not in SBML) is not counted on its own.
- "Wrong solid" = a solid (stated or filled) step that is not part of making the named compound, runs the wrong
  way, or is absent from that organism. Steps that feed a real alternative route are listed as extras, not wrong.
- "EC not in genome" = the EC is missing from KEGG `link/enzyme/<org>` for that organism.
- PathBank: `pb_steps.py find` was run once per row name (`ref/pb_find.txt`). No plant entry exists for any row.
  The few name hits are bacterial or animal (PW000813 asparagine, PW000771 lysine, both E. coli enzyme names;
  PW124207 melatonin, animal kynurenine route). PathBank, SMPDB and MetaCyc web pages were not tried (403 by rule).
- Plant Reactome ContentService is readable and was used for Arabidopsis (taxon 3702) and rice (taxon 4530).

---

## Row 21. Asparagine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: Plant Reactome R-ATH-1119553 "Asparagine biosynthesis" (AAT R-ATH-5631999, NH3-dependent AS
R-ATH-9658628, Gln-dependent AS R-ATH-1120477) and R-ATH-1119354. KEGG ath00250 (ASN1 to ASN3, EC 6.3.5.4;
EC 6.3.1.1 has no ath gene). PathBank PW000813 (E. coli, cross-check only).

Counts: reference 3, matched solid 3, matched possible 0, missing 0, wrong solid 2.

- Matched: AAT r4, Gln-dependent AS r5, NH3-dependent AS r6 (hidden summary of r5 + r11; paper lump r1 covers the
  same ammonium to asparagine route).
- Extra: r11 glutamine synthetase (supplies the amide donor, real in ath).
- Wrong solid: r2 asparagine to "asparagine amide group" (asparaginase, breakdown, product is not a compound),
  r3 asparagine to "amino group of asparagine" (asparagine aminotransferase, breakdown).
- Wrong enzyme label: "Homologues of asparagine synthetase" (Plant Reactome projection text) on r5, r6.
- Possible wrong: r7, r8, r9 are common-sense copies of solid r4, r5, r6. r12 to r18 are glutamate side reactions;
  r12 and r13 write GOGAT backwards (Glu to Gln + 2-oxoglutarate). r18 EC 1.4.3.11 is not in the ath genome.

Drawing faults: L-Asp, asparagine and L-Asn appear as separate nodes; dashed copies R7 to R9 sit beside the solid
steps; the top half is a tangle of dashed glutamate steps.

## Row 22. Lysine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: Plant Reactome R-ATH-1119419 "Lysine biosynthesis VI" (DAP aminotransferase route, plastid). KEGG
M00527 (DAP aminotransferase pathway, COMPLETE in ath; K10206 EC 2.6.1.83, R07613). PathBank PW000771 (E. coli
succinyl route, not plant).

Counts: reference 7, matched solid 6, matched possible 1, missing 0, wrong solid 1.

- Matched: AK r3, ASADH r4, DHDPS r5, DHDPR r6, DAP epimerase r10, DAP decarboxylase r11 (r1, r2 are paper copies).
- Possible confirmed: r13 LL-DAP aminotransferase (EC 2.6.1.83, ath gene AT4G33680 in KEGG), the plant step. It is
  written backwards and dashed; it should be solid in the forward direction.
- Wrong solid, wrong direction: r12 L-homoserine to aspartate semialdehyde (homoserine dehydrogenase run backwards;
  KEGG grow rule, R01773 in KEGG's written direction).
- Wrong route chosen: the frame took KEGG M00016 (bacterial succinyl-DAP) instead of M00527. Possible wrong: 28
  steps from map00300 (succinyl r7 to r9, acetyl r19 r25 r28, DAP dehydrogenase r20 r24, AAA pathway r14 to r18,
  r22, r23, r26, r27, r30, r37, LysW r31 to r35, peptidoglycan r21 r29, acetate r36). 23 of them have ECs not in
  the ath genome.

Drawing faults: 28 dashed bacterial and fungal steps swamp the 9 solid ones. Lysine is drawn as two nodes
("S-lysine", "l-lysine") and meso-DAP as two nodes under two names.

## Row 23. Glycerol biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: PMID 32480969 (glycerol synthesis in Arabidopsis: G3PDH GLY1, G3P phosphatase). KEGG ath00564
(GLY1 AT2G40690, EC 1.1.1.8), ath00561, EC 3.1.3.21 in the ath genome. KEGG M00098 "Acylglycerol degradation"
(TAG to DAG to MAG to glycerol, the lipolysis source). No PathBank entry found (only TAG and glycerol metabolism
entries, not plant). Plant Reactome has only "Glycerol degradation I" for ath.

Counts: reference 5, matched solid 4, matched possible 0, missing 1, wrong solid 7.

- Matched: G3P to glycerol r4; lipolysis TAG to DAG r5, DAG to MAG r11, MAG to glycerol r7.
- Missing: DHAP to glycerol 3-phosphate (G3PDH, EC 1.1.1.8, GLY1).
- Wrong solid: r1 linolenoyl monoglyceride to OPDA monoglyceride (jasmonate chemistry, PMID 38656153), r2 DAG +
  fatty acid to TAG (DGAT, uses up glycerol backbone), r3 PC + DAG to PC + DAG (PDCT, same compounds both sides),
  r6 phosphatidate to DAG (TAG assembly), r8 G3P + acyl-CoA to LPA (GPAT, consumes G3P), r10 DAG to phosphatidate
  (DGK).
- Wrong direction: r9 glycerol to G3P (glycerol kinase, the breakdown direction; r4 already gives the right one).
- Possible wrong: r12 phosphatidate + CoA to LPA + acyl-CoA (LPAAT backwards).

Drawing faults: none visible. The R3 self loop (PC + DAG on both sides) reads as nonsense.

## Row 24. Glucitol biosynthesis, Malus domestica. Status: ok

References: PMID 16662490 (apple: NADPH aldose-6-phosphate reductase in source leaves makes sorbitol, NAD sorbitol
dehydrogenase in sinks breaks it down), PMID 7757342 (apple S6PDH is sufficient for sorbitol synthesis). KEGG
mdm genome has EC 1.1.1.200 (A6PR/S6PDH); EC 3.1.3.50 (sorbitol-6-phosphate phosphatase) has no mdm gene in KEGG.
No PathBank entry found ("Glucitol" 0 hits; "Sorbitol" hits are bacterial degradation).

Counts: reference 3, matched solid 1, matched possible 0, missing 2, wrong solid 7.

- Matched: F6P to G6P r12 (PGI, feeds A6PR).
- Missing: G6P to sorbitol-6-phosphate (A6PR, EC 1.1.1.200), sorbitol-6-phosphate to sorbitol (S6PP, EC 3.1.3.50).
  These two are the whole pathway; neither is in the output.
- Wrong solid: r1 sorbitol to fructose (SDH, breakdown), r2 sorbitol to glucose (sorbitol oxidase, breakdown),
  r3 UDP-glucose + F6P to sucrose (SPS/SPP), r5 sucrose to glucose + fructose (invertase), r6 UTP + G1P to
  UDP-glucose, r9 G6P to G1P (sucrose and starch branch).
- Wrong direction: r8 G6P to F6P (the opposite of r12, both solid).
- Extra: r7 hexokinase glucose to G6P (sink tissue source of G6P).
- Possible wrong: r4, r10 sucrose synthase, r11 G1P to G6P.
- Source: the paper (PMID 39729660) is about fruit sugar metabolism; every paper step is breakdown or sucrose.

Drawing faults: fructose 6-phosphate, UDP-glucose and glucose each appear two or three times under different names.

## Row 25. Melatonin biosynthesis, Oryza sativa. Status: abstract_only

References: KEGG M00936 "Melatonin biosynthesis, plants" (COMPLETE in osa: TDC R00685, T5H R12659, SNAT R02911,
ASMT R03130). PMID 27600803 review (second route: serotonin to 5-methoxytryptamine by ASMT/COMT, then SNAT). No
plant PathBank entry (PW124207 is the animal kynurenine route).

Counts: reference 6, matched solid 5, matched possible 0, missing 1, wrong solid 1.

- Matched: TDC r1, T5H r2, SNAT r8, ASMT r4, 5-methoxytryptamine to melatonin r5.
- Missing: serotonin to 5-methoxytryptamine (ASMT/COMT), so r5 has no source of its substrate.
- Wrong solid: r6 protoporphyrinogen IX to protoporphyrin (PPO, neighbour from PMID 42650206; it is in the SBML).
- Wrong species: r8 lists "hNaa50" (human N-alpha-acetyltransferase 50) as an enzyme.
- Possible: r9 TPH (EC 1.14.16.4, not in the osa genome) and r10 5-HTP to serotonin are the animal route; not
  confirmed in rice. r7 protein acetylation is off topic.

Drawing faults: the R4 side molecule label "S-adenosyl..." runs off the right edge. Serotonin is drawn three times.

## Row 26. 1H-Indole-3-acetic acid biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: PMID 22025721 (TAA1 then YUCCA is the main route in Arabidopsis). Plant Reactome R-ATH-1119486
"IAA biosynthesis I". KEGG ath genome has EC 2.6.1.99 (TAA1) and EC 1.14.13.168 (YUCCA). No PathBank entry found.

Counts: reference 2, matched solid 1, matched possible 1, missing 0, wrong solid 1.

- Matched: Trp to indole-3-pyruvate r2 (TAA1).
- Possible confirmed: r3 indole-3-pyruvate to IAA (YUCCA). It should be solid; ath has the gene.
- Wrong solid: r1 IAA + amino acids to "IAA conjugation" (GH3, inactivates IAA; product is a process word).
- Possible: r4 IBA to IAA is a real minor source (not counted in the reference).
- Not counted: the IAOx, IAM and IAN routes in Plant Reactome are absent; they are minor in Arabidopsis.

Drawing faults: none.

## Row 27. Propanoic acid biosynthesis, Arabidopsis thaliana. Status: ok

References: no readable source gives a route that makes free propanoate in Arabidopsis. KEGG map00640 and M00013
"Malonate semialdehyde pathway, propanoyl-CoA => acetyl-CoA" describe breakdown. Plant Reactome R-ATH-1119479
"Valine degradation" is the only readable ath route that forms the propanoyl unit (propionyl-CoA, 7 steps).
No PathBank entry found (propanoate entries are bacterial or animal).

Counts: reference none readable, matched solid 0, matched possible 0, missing not judged, wrong solid 10.

- Wrong solid: every solid step uses up propanoate or propionyl-CoA or is a side transamination: r1 propanoate to
  propionyl-CoA, r2 propionyl-CoA to 3-hydroxypropionate, r3, r4 (to acetyl-CoA + bicarbonate), r11, r13 (to
  acryloyl-CoA, M00013), r6, r7 (beta-alanine transamination), r8 (glycine), r9 (GABA).
- Wrong direction: the whole row is propionate breakdown (PMID 39703930), not biosynthesis.
- Wrong enzyme: r1 EC 6.2.1.13 is not in the ath genome (propionate-CoA ligase is EC 6.2.1.17).
- None of the 7 valine degradation steps that form propionyl-CoA appear.

Drawing faults: none visible. The hidden summary r10 is correctly not drawn.

## Row 28. Isopentyl alcohol biosynthesis, Cucumis melo. Status: ok

References: PMID 20065117 (PMC2826658; melon fruit: CmBCAT1 transaminates Leu, keto acids are turned into the
volatiles). KEGG cmo genome: EC 2.6.1.42 present, EC 2.6.1.6 absent, EC 4.1.1.72 absent, ADH EC 1.1.1.1 and
1.1.1.2 present. No PathBank entry found.

Counts: reference 3, matched solid 1, matched possible 2, missing 0, wrong solid 2.

- Matched: Leu + 2-oxoglutarate to 4-methyl-2-oxopentanoate r15.
- Possible confirmed: r16 keto acid to 3-methylbutanal (decarboxylase not identified in melon), r17
  3-methylbutanal to isoamyl alcohol (ADH; cmo genes exist, could be solid). r4 and r5 are paper copies.
- Wrong solid: r6 isoamyl alcohol + acetic acid to isoamyl acetate (ester, uses up the product; plant AAT uses
  acetyl-CoA). r20 acetyl-CoA to acetate (acetyl-CoA synthetase run backwards).
- Wrong enzyme: r15 carries EC 2.6.1.6, not in the cmo genome; BCAT is EC 2.6.1.42.
- Wrong species: the paper (PMID 36766020) is about yeast fermentation of melon juice. Enzymes named
  "S. cerevisiae", "yeast", "Suc2 invertase", "Oenococcus", "Lactobacillus", "Pediococcus".
- Possible wrong: r1 to r3, r7 to r13 (wine fermentation chemistry), r18, r19.

Drawing faults: none visible; organism names shown in enzyme boxes.

## Row 29. Benzyl alcohol biosynthesis, Petunia x hybrida. Status: abstract_only

References (no KEGG genome for petunia): PMID 22988098 (CHD, core beta-oxidative route), 19659733 (KAT1 thiolase),
35292635 (BS heterodimer: benzoyl-CoA to benzaldehyde), 42443198 (benzaldehyde reductases make benzyl alcohol),
42136023 (two-step benzoyl-CoA to benzyl alcohol). No PathBank entry found.

Counts: reference 6, matched solid 5, matched possible 1, missing 0, wrong solid 9.

- Matched: PAL r11, CNL r12, CHD r13 (one step for hydratase + dehydrogenase, a lump; note), KAT r14, BS r9.
  r7 Phe to benzyl alcohol is a paper lump of the whole route.
- Possible confirmed: r10 benzaldehyde to benzyl alcohol (BAR). This is the named final step; it should be solid.
- Wrong solid (downstream esters, SA and other volatiles): r1 benzyl acetate, r2 and r19 benzyl benzoate,
  r20 phenylethyl benzoate, r21 phenylacetaldehyde to phenylethanol, r3 benzyl benzoate to benzyl salicylate,
  r4 benzyl salicylate to SA, r17 benzyl benzoate to benzoic acid, r5 benzyl alcohol to conjugates.
- Extras: r6 conjugates to benzyl alcohol (glycoside release), r8 benzoic acid to benzoyl-CoA.
- Wrong enzyme id: r1 (benzyl alcohol acetyltransferase) carries UniProt Q6E593, the BPBT benzoyltransferase.
- Possible wrong: r18 phenylpyruvate to "most measured compounds".

Drawing faults: benzaldehyde and benzyl alcohol drawn twice (peroxisome and cytosol); a node named "most measured
compounds"; ethylene regulation lines cross the top.

## Row 30. Methyl-1-propanol biosynthesis, Cucumis melo. Status: failed (no paper, no steps)

References: PMID 20065117 (CmBCAT1 transaminates Val in melon fruit); the route is Val to 3-methyl-2-oxobutanoate
to 2-methylpropanal to 2-methyl-1-propanol. KEGG cmo genome has EC 2.6.1.42 and ADH. No PathBank entry found.

Counts: reference 3, matched solid 0, matched possible 0, missing 3, wrong solid 0.

- Missing: all three steps. The row name lost its locant ("2-methyl-1-propanol", isobutanol), so paper search and
  the KEGG frame found nothing; the search loop proposed no step.

Drawing faults: no SVG and no SBML were written.

## Row 31. Oxalic acid biosynthesis, Oryza sativa. Status: ok

References: Plant Reactome R-OSA-1119312 "Photorespiration" (RuBP oxygenation, 2-phosphoglycolate phosphatase,
glycolate oxidase). KEGG osa00630 (GLO genes, oxalate on the map). PMID 16595582 (oxalate in rice leaves does not
depend on GLO; the glyoxylate to oxalate step is unsettled in rice). No PathBank entry found.

Counts: reference 4, matched solid 3, matched possible 1, missing 0, wrong solid 2.

- Matched: RuBP + O2 to 3PG + 2-phosphoglycolate r11, 2-phosphoglycolate to glycolate r12, glycolate to glyoxylate
  r2. r1 is a paper lump of r11 + r12.
- Possible confirmed (weakly): r9 glyoxylate to oxalate (EC 1.2.3.5 not in the osa genome; route unsettled).
- Wrong solid: r3 glyoxylate to "acetic acid" by GLO (should be oxalate), r4 "acetic acid" to CO2 + H2O2 by OxO
  (that is oxalate oxidase, which breaks oxalate down). The compound was mapped to acetic acid, CHEBI:15366.
- Wrong source: the paper (PMID 43155486) is about an engineered chloroplast GOC bypass in transgenic rice, not
  native oxalate synthesis. Its text uses "acetic acid" where oxalate is meant, and the extract copied it.
- Possible wrong: r5 to r8 are common-sense copies of r1 to r4.

Drawing faults: none visible; "acetic acid" labels where oxalic acid is meant.

## Row 32. Phenylacetaldehyde biosynthesis, Petunia x hybrida. Status: abstract_only

References: PMID 16766535 (petunia phenylacetaldehyde synthase, Phe to phenylacetaldehyde in one step).
No PathBank entry found.

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 0.

- Matched: r1 (PAAS, UniProt Q0ZQX0). r2 is a dashed copy of r1.

Drawing faults: the dashed copy R2 duplicates the solid step.

## Row 33. Methyl-1-butanol biosynthesis, Cucumis melo. Status: ok

References: PMID 20065117 (CmBCAT1 transaminates Ile); route Ile to 3-methyl-2-oxopentanoate to 2-methylbutanal to
2-methyl-1-butanol. KEGG cmo genome has EC 2.6.1.42 and ADH. No PathBank entry found.

Counts: reference 3, matched solid 1, matched possible 0, missing 2, wrong solid 0.

- Matched: Ile + 2-oxoglutarate to 3-methyl-2-oxopentanoate r1.
- Missing: decarboxylation to 2-methylbutanal; reduction to 2-methyl-1-butanol. The output stops at the keto acid.
  The row name lost its locant, so no paper was found.

Drawing faults: none.

## Row 34. Methylpropanal biosynthesis, Cucumis melo. Status: failed (no paper, no steps)

References: PMID 20065117; route Val to 3-methyl-2-oxobutanoate (BCAT) to 2-methylpropanal. No PathBank entry found.

Counts: reference 2, matched solid 0, matched possible 0, missing 2, wrong solid 0.

- Missing: both steps. The name lost its locant ("2-methylpropanal").

Drawing faults: no SVG and no SBML were written.

## Row 35. (4-Hydroxyphenyl)ethanol biosynthesis, Rhodiola rosea. Status: ok (no solid step)

References: PMID 29277428 (Rhodiola salidroside pathway: a PLP-dependent 4-HPAA synthase turns Tyr directly into
4-hydroxyphenylacetaldehyde, then 4-HPAA reductase gives tyrosol; the older decarboxylase plus deaminase route is
not the one Rhodiola uses). No KEGG genome. No PathBank entry found.

Counts: reference 2, matched solid 0, matched possible 0, missing 2, wrong solid 0.

- Missing: Tyr to 4-HPAA (4HPAAS), 4-HPAA to tyrosol (4HPAR).
- Possible wrong: r1 Tyr to tyramine (the older proposal, not the Rhodiola route), r2 tyramine to tyrosol with
  "tyramine beta-hydroxylase" (wrong enzyme: that enzyme makes octopamine; the step lumps deamination and reduction).
- The row name lost its locant ("2-(4-hydroxyphenyl)ethanol", tyrosol), so no paper was found.

Drawing faults: target label "4-hydroxyphenyl)ethanol" has an unmatched bracket.

## Row 36. Pantothenate biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: Plant Reactome R-ATH-1119496 "Pantothenate biosynthesis I" (Val to KIV, KPHMT, pantothenate synthetase).
KEGG M00119 and M00913 (KPR EC 1.1.1.169; spermine to 3-aminopropanal to beta-alanine). KEGG ath genome: EC
4.1.1.11 (aspartate decarboxylase) absent; EC 1.5.3.17, 1.2.1.3, 1.3.1.2, 3.5.2.2, 3.5.1.6 present (plant
beta-alanine from polyamines and uracil). PathBank PW000032 "Pantothenate and CoA Biosynthesis" is not plant.

Counts: reference 9, matched solid 8, matched possible 0, missing 1, wrong solid 5.

- Matched: Val to KIV r3, KPHMT r4, KPR r1, pantothenate synthetase r2, spermine to 3-aminopropanal r21,
  3-aminopropanal to beta-alanine r8, dihydrouracil to 3-ureidopropionate r11, 3-ureidopropionate to beta-alanine r9.
- Missing: uracil to dihydrouracil (present only backwards, r10).
- Wrong solid: r5 Asp to beta-alanine (bacterial PanD; plants have no gene; it passed on EC 4.1.1.15, glutamate
  decarboxylase), r13 pantothenate kinase and r17 PPCS (CoA synthesis, past the target).
- Wrong direction: r10 dihydrouracil to uracil, r19 2,3-dihydroxy-3-methylbutanoate to acetolactate (valine
  synthesis run backwards). Both from the KEGG grow rule in KEGG's written direction.
- Extra: r20 dihydroxy-methylbutanoate to KIV (the KIV supply from the BCAA pathway).
- Possible: r34 duplicates r1. r7 acetolactate synthase is a real feeder. The other 19 possible steps are CoA and
  ACP chemistry or bacterial and archaeal alternatives (r25, r26, r30, r32, r33 have ECs not in the ath genome).

Drawing faults: 21 dashed CoA and ACP steps fill most of the canvas; the pantothenate chain is hard to follow.

## Row 37. Butanal biosynthesis, Arabidopsis thaliana. Status: failed (no paper, no steps)

References: none readable. KEGG has butanal (C01412) only on map00650 (butanoyl-CoA to butanal, EC 1.2.1.57,
not in the ath genome). No plant route found. No PathBank entry found.

Counts: reference none readable, matched solid 0, matched possible 0, missing not judged, wrong solid 0.

Drawing faults: no SVG and no SBML were written.

## Row 38. Phenylethanol biosynthesis, Solanum lycopersicum. Status: ok (no solid step)

References: PMID 16698923 (tomato AADC: Phe to phenethylamine, first step to 2-phenylethanol), PMID 17644147
(tomato PAR1/PAR2: phenylacetaldehyde to 2-phenylethanol). KEGG sly genome has EC 4.1.1.28/4.1.1.53. The amine
oxidase step (phenethylamine to phenylacetaldehyde) is implied by the route. No PathBank entry found.

Counts: reference 3, matched solid 0, matched possible 1, missing 2, wrong solid 0.

- Possible confirmed: r1 phenylacetaldehyde to 2-phenylethanol (PAR; tomato enzyme known, could be solid).
- Missing: Phe to phenethylamine (AADC), phenethylamine to phenylacetaldehyde.
- The name lost its locant ("2-phenylethanol"), so no paper was found.

Drawing faults: none.

## Row 39. Nicotinic acid biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG ath00760 (NUDX19 EC 3.6.1.22 and AT4G29680 EC 3.6.1.9 NAD to NMN; EC 3.1.3.5 NMN to nicotinamide
riboside; URH1/URH2 EC 3.2.2.3 riboside to nicotinamide; SRT1/SRT2 NAD to nicotinamide; NIC1 to NIC3
nicotinamidase). PMID 17335512 (NIC1 makes nicotinic acid from nicotinamide in the NAD salvage pathway).
PathBank PW000151 "Nicotinate and Nicotinamide Metabolism" is not plant.

Counts: reference 5, matched solid 1, matched possible 1, missing 3, wrong solid 10.

- Matched: nicotinamide to nicotinate r1 (nicotinamidase).
- Possible confirmed: r15 NAD to NMN (ath genes exist).
- Missing: NMN to nicotinamide riboside, riboside to nicotinamide, NAD to nicotinamide (sirtuin or PARP).
- Wrong solid (uses up nicotinate or wrong chemistry): r2 NAPRT, r3 NaMN to NaAD, r4 NaAD to NAD (Preiss-Handler,
  downstream), r11 NMN to NaAD (wrong substrate), r5, r6, r10 glucosides, r8, r9 pentosides, r7 trigonelline.
- Extra, unverified: r14 trigonelline to nicotinate (not in KEGG ath00760).
- Wrong enzyme: r6 EC 2.4.1.196 is not in the ath genome.
- Possible wrong: r16 (EC 3.5.1.42) and r18 (EC 3.2.2.14), both absent from the ath genome; r12 rhamnoside;
  r13 6-hydroxynicotinate (bacterial). r17 NMN to NAD is real but not part of making nicotinate.

Drawing faults: "methyl NA" node is not joined to trigonelline; transports T2, T3 have the same place on both sides.

## Row 40. Pyridoxine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: Plant Reactome R-ATH-1119534 "PLP salvage" (SOS4 kinase on PN, PM, PL; PDX3 oxidase on PNP and PMP).
KEGG M00916 (PDX1 + PDX2 PLP synthase from R5P + G3P + Gln, COMPLETE in ath). PMID 21533842 (PLR1 reduces
pyridoxal to pyridoxine). KEGG ath00750 (EC 3.1.3.74 PLP phosphatase). PathBank PW000053 "Vitamin B6 Metabolism"
is not plant.

Counts: reference 8, matched solid 4, matched possible 0, missing 4, wrong solid 1.

- Matched: PN to PNP r5, PNP to PLP r7, PM to PMP r8, PMP to PLP r6 (r4 copy).
- Missing: PDX1/PDX2 de novo PLP synthesis, PL to PLP (SOS4), PLP to PL (phosphatase), PL to PN (PLR1). The
  output has the salvage half only; the de novo core and the one step that makes free pyridoxine are absent.
- Wrong solid: r1 PMP to PNP (no such reaction; PDX3 makes PLP from both).
- Possible wrong: r9 copy of r1, r11 EC 2.6.1.54 (not in the ath genome), r2 nitrate to ammonium (off topic).

Drawing faults: PMP and pyridoxamine phosphate are two nodes; PNP and pyridoxine phosphate are two nodes.

---

## Totals

| row | name | organism | status | ref | matched solid | matched possible | missing | wrong solid |
|---|---|---|---|---|---|---|---|---|
| 21 | Asparagine | A. thaliana | abstract_only | 3 | 3 | 0 | 0 | 2 |
| 22 | Lysine | A. thaliana | abstract_only | 7 | 6 | 1 | 0 | 1 |
| 23 | Glycerol | A. thaliana | abstract_only | 5 | 4 | 0 | 1 | 7 |
| 24 | Glucitol | Malus domestica | ok | 3 | 1 | 0 | 2 | 7 |
| 25 | Melatonin | Oryza sativa | abstract_only | 6 | 5 | 0 | 1 | 1 |
| 26 | Indole-3-acetic acid | A. thaliana | abstract_only | 2 | 1 | 1 | 0 | 1 |
| 27 | Propanoic acid | A. thaliana | ok | none readable | 0 | 0 | not judged | 10 |
| 28 | Isopentyl alcohol | Cucumis melo | ok | 3 | 1 | 2 | 0 | 2 |
| 29 | Benzyl alcohol | Petunia x hybrida | abstract_only | 6 | 5 (1 lump) | 1 | 0 | 9 |
| 30 | Methyl-1-propanol | Cucumis melo | failed | 3 | 0 | 0 | 3 | 0 |
| 31 | Oxalic acid | Oryza sativa | ok | 4 | 3 | 1 | 0 | 2 |
| 32 | Phenylacetaldehyde | Petunia x hybrida | abstract_only | 1 | 1 | 0 | 0 | 0 |
| 33 | Methyl-1-butanol | Cucumis melo | ok | 3 | 1 | 0 | 2 | 0 |
| 34 | Methylpropanal | Cucumis melo | failed | 2 | 0 | 0 | 2 | 0 |
| 35 | (4-Hydroxyphenyl)ethanol | Rhodiola rosea | ok | 2 | 0 | 0 | 2 | 0 |
| 36 | Pantothenate | A. thaliana | abstract_only | 9 | 8 | 0 | 1 | 5 |
| 37 | Butanal | A. thaliana | failed | none readable | 0 | 0 | not judged | 0 |
| 38 | Phenylethanol | Solanum lycopersicum | ok | 3 | 0 | 1 | 2 | 0 |
| 39 | Nicotinic acid | A. thaliana | abstract_only | 5 | 1 | 1 | 3 | 10 |
| 40 | Pyridoxine | A. thaliana | abstract_only | 8 | 4 | 0 | 4 | 1 |
| | **total** | | | **75** | **44** | **8** | **23** | **58** |

## Three most common causes of wrong or missing steps

1. **Off-target paper content is drawn solid.** The paper is about breakdown, a downstream product, another
   organism or an engineered system, and its steps become stated: row 21 (asparagine breakdown), 23 (jasmonate,
   TAG assembly), 24 (sorbitol breakdown, sucrose), 27 (propionate breakdown), 28 (yeast wine fermentation),
   29 (benzyl esters, SA), 31 (engineered GOC bypass, "acetic acid" copied for oxalate), 39 (nicotinate
   conjugates, NAD salvage). Paper extract gives 42 of the 58 wrong solid steps.
2. **Breakdown or reversed steps inside a biosynthesis row.** Direction is taken from KEGG's written equation or
   from a paper that describes catabolism: row 22 r12, 23 r9, 24 r8, 27 (whole row), 28 r20, 36 r10 and r19.
   The plant route is also passed over for a bacterial one: row 22 (M00016 instead of M00527, so the plant DAP
   aminotransferase stays dashed), row 36 (bacterial aspartate decarboxylase made solid through the GAD EC).
3. **Core steps missing when no paper is found or KEGG names the pathway differently.** Five row names lost their
   leading locant (2-methyl-1-propanol, 2-methyl-1-butanol, 2-methylpropanal, 2-(4-hydroxyphenyl)ethanol,
   2-phenylethanol), so paper search and the KEGG frame found nothing: rows 30, 33, 34, 35, 38 (11 missing).
   Rows 24 (A6PR, S6PP), 39 (NAD to nicotinamide legs) and 40 (PDX1/PDX2, PLR1) miss the defining steps
   (9 missing).

Also seen: final named steps left dashed although the organism has the gene (row 26 YUCCA, row 29 BAR, row 28 ADH,
row 38 PAR); human or microbe names as enzymes (row 25 hNaa50, row 28 yeast and lactic bacteria).

---

## Where the wrong solid steps come from

Method: for each solid step I read its status and evidence in pathway.json (`src.py`, output `src_all.tsv`). A
stated step whose evidence holds a paper PMID (not from the search loop) counts as paper extract. For a filled step,
the first evidence entry that carries a promote reason decides. Note wording mapped by grep in `slim/t2pw_slim`:
"KEGG module Mxxxxx" with organism genes = module frame in `lookup/kegg.py`; "on a route to" = on_route and
"chained to the pathway's stated and filled steps" = grow, both in `lookup/kegg.py`; "joins A and B, which the
pathway already has" = KEGG connect in `lookup/kegg_link.py` (job 21); "found by the search loop" =
`llm/agent_ground.py`; "Plant Reactome" db entry = `lookup/reactome.py`. No step in rows 21 to 40 carries the
promote notes for bridge, one_sided, spontaneous or class_map (`lookup/kegg_promote.py`, `kegg_onesided.py`,
`kegg_free.py`), nor a PlantCyc entry. No step was unclear.

### Wrong solid steps (58)

| source | count | rows | examples |
|---|---|---|---|
| paper extract (stated, paper PMID) | 42 | 21, 23, 24, 25, 26, 27, 28, 29, 31, 39, 40 | row 31 r3 glyoxylate to "acetic acid" (PMID 43155486); row 24 r1 sorbitol to fructose (PMID 39729660); row 39 r6 nicotinate N-glucoside (PMID 31611893) |
| agent loop (search loop, KEGG reaction id) | 8 | 23, 24, 27 | row 23 r9 glycerol kinase (R00847); row 24 r8 G6P to F6P (R00771); row 27 r11 3-hydroxypropionyl-CoA (R03158) |
| KEGG rule: grow (map, chained through a shared compound, written direction) | 5 | 22, 36 | row 22 r12 homoserine to aspartate semialdehyde (R01773, backwards); row 36 r10 dihydrouracil to uracil (R00978, backwards); row 36 r13 pantothenate kinase (R03018) |
| KEGG rule: module frame | 2 | 27, 36 | row 36 r5 aspartate decarboxylase (M00119, R00489, passed on EC 4.1.1.15 GAD genes); row 27 r13 propionyl-CoA to acryloyl-CoA (M00013) |
| KEGG rule: connect (kegg_link, joins two compounds the pathway has) | 1 | 28 | row 28 r20 acetyl-CoA to acetate (R00235, direction turned) |
| KEGG rule: on_route, bridge, one_sided, spontaneous, class_map | 0 | | |
| database fill: Plant Reactome, PlantCyc, Rhea alone | 0 | | |
| unclear | 0 | | |

Within paper extract, 27 of the 42 come from three rows: row 27 (8, propionate breakdown paper), row 29 (9,
benzyl ester and SA paper), row 39 (10, nicotinate conjugation and NAD salvage papers).

### Matched solid steps (44), for comparison

One count per matched reference step; when several output steps match one reference step, the first one listed in
that row's section decides.

| source | count | rows |
|---|---|---|
| paper extract | 16 | 25, 29, 31, 32, 36, 39, 40 |
| KEGG rule: module frame | 9 | 22, 31, 36 |
| agent loop (search loop) | 9 | 23, 26, 28, 33, 40 |
| KEGG rule: on_route | 5 | 22, 36 |
| database fill: Plant Reactome | 3 | 21 |
| KEGG rule: connect (kegg_link) | 2 | 23, 24 |
| KEGG rule: grow, bridge, one_sided, spontaneous, class_map; PlantCyc | 0 | |

Reading the two together: the module frame is mostly right (9 matched, 2 wrong; both wrong ones come from a
module whose EC check passed on a different enzyme or a breakdown module). On_route is clean here (5 matched,
0 wrong). Grow gives only wrong steps (0 matched, 5 wrong), 3 of them backwards. The search loop is mixed
(9 matched, 8 wrong; the wrong ones are lipid assembly and sugar branch reactions in rows 23 and 24). Paper extract
gives the most of both (16 matched, 42 wrong), and the wrong ones follow off-target papers.
