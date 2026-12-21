# plant03: rows 41 to 60 of slim-1to100-v2, compared with online references

Runs: `C:/t/vis-runs/slim-1to100-v2/runs`. Drawings rendered to `C:/t/slimfetch/cmp/plant03/png/` (rows 45, 49, 52
have no drawing because the run failed). Helper output in this folder: `compact.txt` (solid and possible lists),
`dump_all.txt` (every step with enzymes and evidence ids), `src_all.tsv` (source of every solid step), `ref/` (KEGG
entries and reaction lists, KEGG organism EC lists for ath, mdm, sly, zma, Plant Reactome step lists `pr_*.txt`,
PubMed abstracts, PathBank find output `pb_find.txt`). Scripts: `dump.py`, `compact.py`, `src.py`, `ecchk.py`,
`pr.py`, `pm.py` (copied from plant02), `ev.py` (evidence of chosen steps), `kegg.py`, `rx.py` (KEGG reactions with an
organism gene check), `prlist.py` (Plant Reactome pathway names).

How I counted (same rules as plant01 and plant02):
- A reference step is matched by its main compounds. Duplicates in the output count once. A hidden summary step
  (`summary_of` set) is not counted on its own. A lump that covers several reference steps counts as one match;
  the other reference steps it covers are counted as missing, with a note.
- "Wrong solid" = a solid (stated or filled) step that is not part of making the named compound, runs the wrong
  way, or is absent from that organism. Steps that recycle or feed a precursor and are real in the organism are
  listed as extras, not wrong. Neighbour steps are in the SBML, so they are judged like any solid step.
- "EC not in genome" = the EC is missing from KEGG `link/enzyme/<org>`.
- PathBank: `pb_steps.py find` was run once per row name (`ref/pb_find.txt`). No entry is a plant pathway. Name hits
  are human or bacterial (for example PW000049 Lactose Synthesis, PW000037 Spermidine and Spermine Biosynthesis,
  PW002039 Aminopropylcadaverine Biosynthesis, PW000004 Glutathione Metabolism). Eight names had no match at all:
  butyl acetate, propanal, butanedione, dihydroxyphenyl, stachyose, linamarin, phytol, hexenal. PathBank, SMPDB and
  MetaCyc web pages were not tried (403 by rule).
- Plant Reactome ContentService was used for Arabidopsis (3702), maize (4577), tomato (4081) and apple (3750).

---

## Row 41. Butyl acetate biosynthesis, Malus domestica. Status: abstract_only

References: PubMed abstract PMID 15955071 (MpAAT1 makes butyl acetate from 1-butanol and acetyl-CoA, among other
esters); PMID 16131130 (apple AAT activity). KEGG C12304 butyl acetate has no reaction. Plant Reactome apple has no
ester pathway. No PathBank entry found.

Counts: reference 1, matched solid 0, matched possible 1, missing 0, wrong solid 3.

- Possible confirmed: r8 1-butanol + acetyl-CoA to butyl acetate (AAT). This is the named step and it is only dashed
  (common sense, search loop). PMID 15955071 supports it; it could be solid.
- Generic class steps, neither match nor wrong: r1 CoA donors + alcohol acceptors to esters, r2 alcohol to esters.
- Wrong solid (other esters of the same enzyme, not butyl acetate): r4 2-methylbutyl acetate, r5 hexyl acetate,
  r6 cis-3-hexenyl acetate (paper extract, PMIDs 15955071 and 16131130).
- Possible: r7 is a dashed copy of solid r6.
- Upstream supply of 1-butanol is not described in any reference I could read, so it is not counted.

Drawing faults: none visible. R6 (solid) and R7 (dashed) draw the same reaction twice.

## Row 42. Indole biosynthesis, Zea mays. Status: abstract_only

References: Plant Reactome R-ZMA-1119494 "Tryptophan biosynthesis" (anthranilate synthase, PAT, PAI, IGPS, IGP
lyase); KEGG M00023. No PathBank plant entry (hits are bacterial quorum sensing and drugs).

Counts: reference 5, matched solid 1, matched possible 0, missing 4, wrong solid 2.

- Matched: r1 indole-3-glycerol phosphate to indole (IGL, paper extract PMID 15110684).
- Missing: chorismate to anthranilate, anthranilate to PR-anthranilate, PR-anthranilate to CdRP, CdRP to
  indole-3-glycerol phosphate. None is in the output, solid or possible.
- Wrong solid (indole use, not indole making): r2 "volatile indole" to DIMBOA-glucoside (a lump of the BX2 to BX9
  chain, paper extract PMID 40007166); r30 indole to "benzoxazinoids" (search loop, PMID 25683900). r30 names BX1 as
  the enzyme, but BX1 is the IGP lyase; the indole-consuming enzyme is BX2.
- Possible wrong: r4 to r28, 25 steps of fungal indole diterpene synthesis (paspaline, paxilline, lolitrem,
  aflatrem) from KEGG map00403 / M00661. They are not maize metabolism. r3 is a copy of r30; r29 indole to
  "volatile indole" is not a reaction. r31 indole to tryptophan (TSB) is real but consumes indole.

Drawing faults: the drawing is 6629 px wide; the 25 fungal dashed steps take most of it and the overview is
unreadable. The R4 line puts an arrowhead into indole-3-glycerol phosphate, which is R4's input.

## Row 43. Glutathione biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00118 (R00894 GSH1 EC 6.3.2.2, R00497 GSH2 EC 6.3.2.3, both with ath genes); Plant Reactome
R-ATH-1119483 (glutathione synthetase). PathBank PW000004 is human glutathione metabolism (not used).

Counts: reference 2, matched solid 2, matched possible 0, missing 0, wrong solid 13.

- Matched: r8 Glu + Cys to gamma-glutamylcysteine (plastid); r20 and r66 gamma-glutamylcysteine + Gly to GSH.
- Extras (recycle precursors, real in ath): r5 GSSG to GSH, r16 5-oxoproline to glutamate, r17 Cys-Gly to Gly + Cys,
  r34 gamma-glutamyl amino acid to 5-oxoproline.
- Wrong solid:
  - r4 GSH + NADP+ to GSSG + NADPH, EC 1.8.1.7: glutathione reductase written backwards (KEGG R00115 written
    direction). Paper extract PMID 42781382, with KEGG map and search loop evidence.
  - Breakdown or use of GSH, paper extract (PMIDs 42781382 and others): r6 dehydroascorbate + GSH to ascorbate,
    r7 GSH to nothing, r10 xenobiotic conjugation, r11 aldoxime + GSH, r14 GSH to 5-oxoproline + Cys-Gly, r15 GSH to
    Glu + Cys-Gly.
  - Unrelated, paper extract: r1, r2, r3 superoxide steps (neighbour), r12 glucosinolates to sulfated aglucones
    (myrosinase).
  - KEGG on_route: r35 R-S-glutathione to R-S-Cys-Gly (EC 2.3.2.2), r36 R-S-Cys-Gly to S-substituted Cys. The note
    says "on a route to glutathione", but both steps lead away from GSH (conjugate breakdown).
- Possible wrong: all 46. None is a biosynthesis step. They include trypanothione and glutathionylspermidine steps
  (r47, r48, r54, r55, r60 to r65; trypanosome, not plant), pentose phosphate steps (r29, r31, r49, r78), polyamine
  steps (r30, r37, r42, r52), GOGAT written backwards (r76), insulin reduction (r51). 23 have an EC not in the ath
  genome.

Drawing faults: none serious. The top notice says 46 dashed steps are not drawn. R7 "GSH to water" and R3
"superoxide to nothing" are drawn without a real product.

## Row 44. Phenylethylamine biosynthesis, Solanum lycopersicum. Status: abstract_only

References: PMID 16698923 abstract (LeAADC1A, 1B, 2 make phenethylamine from Phe and tyramine from Tyr); KEGG
R00699 (EC 4.1.1.28 and 4.1.1.53, sly genes present); Plant Reactome R-SLY-1119267 (Phe to phenylacetaldehyde
route, for context). No PathBank tomato entry (PW002027 and copies are bacterial phenylethylamine metabolism).

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 1.

- Matched: r1 Phe to phenethylamine (LeAADC1A, 1B, 2; paper extract).
- Extra: r4 arogenate to Phe (search loop, KEGG R00691). The EC given is 4.2.1.51 (prephenate dehydratase); the plant
  arogenate dehydratase is 4.2.1.91. KEGG R00691 lists both.
- Wrong solid: r2 Tyr to tyramine (same enzymes, different product; paper extract).
- Possible wrong: r3 arogenate to Tyr (feeds tyramine, not phenethylamine).

Drawing faults: none.

## Row 45. Lactose biosynthesis, Arabidopsis thaliana. Status: failed (no paper found)

References: KEGG R00503 UDP-galactose + glucose to lactose (EC 2.4.1.22). The ath genome has no gene for EC
2.4.1.22; lactose synthase is a mammary enzyme. PathBank PW000049 "Lactose Synthesis" is human. No plant reference.

Counts: reference 1, matched solid 0, matched possible 0, missing 1, wrong solid 0.

- Missing: the one lactose synthase step. It may not exist in Arabidopsis at all; an empty output is acceptable.

Drawing faults: no drawing (run failed at extract).

## Row 46. Histamine biosynthesis, Arabidopsis thaliana. Status: ok, only possible steps

References: KEGG R01167 His to histamine (EC 4.1.1.22). The ath genome has no gene for EC 4.1.1.22. No PathBank plant
entry (hits are human receptor and drug pathways).

Counts: reference 1, matched solid 0, matched possible 1, missing 0, wrong solid 0.

- Possible confirmed by KEGG chemistry: r1 His to histamine. Dashed is right, because Arabidopsis has no known
  histidine decarboxylase.
- The only paper (CAD7 aldehyde reductase) is off topic.

Drawing faults: none.

## Row 47. Adenosine biosynthesis, Arabidopsis thaliana. Status: ok

References: KEGG map00230 and the C00212 reaction list: R00183 AMP to adenosine (EC 3.1.3.5), R00192
S-adenosylhomocysteine to adenosine + homocysteine (EC 3.13.2.1), R01562 3'-AMP to adenosine (EC 3.1.3.6); all three
have ath genes. PathBank hits (PW002069, PW002091) are bacterial salvage and degradation.

Counts: reference 3, matched solid 1, matched possible 0, missing 2, wrong solid 5.

- Matched: r8 AMP to adenosine (search loop, R00183).
- Missing: SAH hydrolase (the methyl cycle source of adenosine), 3'-AMP to adenosine.
- Extras (possible, feed AMP): r10 ADP to AMP (apyrase, EC 3.6.1.5). r9 ATP to AMP + PPi has EC 3.6.1.8, not in ath.
- Wrong solid, all paper extract: r1 ATP to 3',5'-cAMP, r2 nucleic acid to 2',3'-cAMP, r5 DMAPP + adenosine
  phosphates to iPRPs, r6 iPRMP to iP, r7 iP to "N-glucosylation". These are cAMP and cytokinin steps.
- Possible wrong: r3 nitrate to ammonium, r4 ammonium to Gln + Glu (neighbour, nitrate paper).

Drawing faults: "N-glucosylation" is drawn as a molecule. The cAMP and cytokinin steps fill most of the canvas.

## Row 48. Propanal biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG C00479 propanal reactions (R02376 propanediol dehydratase, R02377 1-propanol dehydrogenase EC
1.1.1.202, R09097, R00038, R05298). None has an ath gene. Plant Reactome has no propanal pathway. No PathBank entry
found. I found no Arabidopsis propanal biosynthesis reference I could read.

Counts: reference 0, matched solid 0, matched possible 0, missing 0, wrong solid 1.

- Wrong solid: r1 abscisic aldehyde to abscisic acid (AAO3, paper extract PMID 34587326). It is a real Arabidopsis
  step but has nothing to do with propanal; the paper is about AAO3 detoxifying aldehydes.

Drawing faults: none.

## Row 49. Butanedione biosynthesis, Arabidopsis thaliana. Status: failed (no paper found)

References: KEGG map00650: R00226 2 pyruvate to 2-acetolactate (EC 2.2.1.6, ath gene), R10506 2-acetolactate to
diacetyl (oxidative decarboxylation, no enzyme). This is microbial chemistry; no plant reference. No PathBank entry
found.

Counts: reference 2, matched solid 0, matched possible 0, missing 2, wrong solid 0.

Drawing faults: no drawing (run failed at extract).

## Row 50. Aminolevulinic acid biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG M00121 first three steps (R05578 GluRS EC 6.1.1.17, R04109 GluTR EC 1.2.1.70, R02272 GSAM EC
5.4.3.8, all with ath genes); Plant Reactome R-ATH-4827054 (GSAM step). PathBank hits are drug pathways.

Counts: reference 3, matched solid 3, matched possible 0, missing 0, wrong solid 6.

- Matched: r22 Glu to Glu-tRNA (search loop), r21 Glu-tRNA to GSA (search loop; GSA is named
  "S-4-Amino-5-oxopentanoate" here), r1 GSA to ALA (paper extract; r3 is a copy with a misspelled GSA).
- Duplicates: r23 glutamate to GSA is a lump of r22 + r21. It carries EC 1.2.5.1 (pyruvate dehydrogenase, quinone;
  not in ath) and cites KEGG R00239, which is glutamate 5-kinase. Both labels are wrong. r12 is a hidden summary.
- Wrong solid:
  - r4 glycine + succinyl-CoA to ALA (ALA synthase, Shemin route; animal and bacterial; EC 2.3.1.37 has no ath
    gene). Paper extract from PMID 42714178 (Streptomyces). Its organism note says "confirmed in Arabidopsis: KEGG
    ath has genes for EC 1.4.1.4", an unrelated glutamate dehydrogenase.
  - r15 glutamine to succinyl-CoA (multi-step lump, paper extract PMID 42714178).
  - r2 succinic semialdehyde to succinate (paper extract PMID 25840087, unrelated).
  - r9 protoporphyrinogen IX to protoporphyrin IX and r10 protoporphyrin IX to heme (heme branch, downstream of ALA;
    paper extract).
  - r45 succinate to succinyl-CoA (KEGG connect, R00405; it only feeds the wrong ALA synthase route).
- Possible: r5 to r8 tetrapyrrole steps (real, downstream); r13, r14, r37 DOVA route and r19 ALA synthase are wrong
  for plants (r19, r37 ECs not in ath). r20, r24, r26, r44 are copies of matched steps.

Drawing faults: GSA is three separate nodes ("glutamate-1-semialdehyde", "glutatamate-1-semialdehyde",
"S-4-Amino-5-oxopentanoate"), so the C5 chain is broken in the picture. ALA synthase is drawn in a mitochondrion
lane. Notice for 30 undrawn dashed steps is present.

## Row 51. Cadaverine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG R00462 Lys to cadaverine (EC 4.1.1.18; no ath gene); PMID 31364191 abstract (Arabidopsis makes the
cadaverine route only when a Lupinus lysine/ornithine decarboxylase is expressed); PMID 30035374 abstract (Lys
catabolism routes). PathBank PW002039 is bacterial aminopropylcadaverine.

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 16.

- Matched: r12 Lys to cadaverine (paper extract). Its enzymes are the Lupinus transgene and generic LDC names; no
  Arabidopsis enzyme is known, so solid status rests on transgenic data.
- Wrong solid:
  - Cadaverine use, paper extract: r5 and r17 cadaverine to 5-aminopentanal, r6 to piperideine, r7 N-acetylation,
    r10 piperideine to "alkaloid-like metabolites", r14 phenolic conjugates, r15 and r16 aminopropyl products,
    r18 5-aminopentanal to quinolizidine alkaloids (legume, not ath).
  - Other lysine routes, paper extract (neighbour): r19 to r22 Pip and NHP pathway, r23 Lys to alpha-aminoadipate.
  - r4 ornithine to putrescine (ODC; Arabidopsis has no ODC; neighbour, paper extract).
  - r24 cadaverine to aminopropylcadaverine (search loop, R08359).
- Possible: r13 homoagmatine to cadaverine is not an Arabidopsis route; r25 to r32 are copies or further breakdown.
  r31 EC 1.4.1.18 is not in ath.

Drawing faults: 3850 px tall, most of it breakdown; the matched step R12 sits in a small plastid box at the bottom.

## Row 52. xi-1-(3,4-Dihydroxyphenyl)-1,2-ethanediol biosynthesis, Arabidopsis thaliana. Status: failed

References: KEGG map00350: R02532 noradrenaline to DOPEGAL (MAO, EC 1.4.3.4, no ath gene), R04880 DOPEGAL to
3,4-dihydroxyphenylethylene glycol (EC 1.1.1.1). This is catecholamine breakdown in animals; no plant reference. No
PathBank entry found.

Counts: reference 2, matched solid 0, matched possible 0, missing 2, wrong solid 0.

Drawing faults: no drawing (run failed at extract).

## Row 53. DOPA biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: KEGG R00731 and R00031 Tyr to L-DOPA (EC 1.14.18.1; no ath gene); PMID 33638982 abstract (Arabidopsis LigB
cleaves DOPA to muscaflavin and caffeic acid to iso-arabidopic acid in vitro; betalain DOD is from Phytolacca). No
Arabidopsis DOPA pathway in Plant Reactome. PathBank hits are human dopamine signalling.

Counts: reference 1, matched solid 1, matched possible 0, missing 0, wrong solid 8.

- Matched: r10 Tyr to L-DOPA (paper extract, "uncharacterized enzyme"). No Arabidopsis enzyme is known for it.
  Dashed copies r1 and r16 exist; r1 has EC 1.14.18.1, not in ath.
- Wrong solid, all paper extract from betalain engineering papers (betalains are not made by Arabidopsis): r2 DOPA to
  seco-DOPA, r6 dopaquinone to cyclo-DOPA, r7 betanidin, r8 betanin, r13 betaxanthins, r14 and r15 betacyanins.
  r9 DOPA to muscaflavin is a LigB in vitro activity (DOPA use, not DOPA making).
- Possible wrong: r3, r4, r11, r12, r22 to r25 betalain steps; r21 EC 1.10.3.1 not in ath.

Drawing faults: L-DOPA is two nodes. R10, the only solid DOPA-forming step, ends in a separate
"dihydroxyphenylalanine (L-DOPA)" node that joins nothing. Betalamic acid is also drawn twice.

## Row 54. Stachyose biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: Plant Reactome R-ATH-1119417 (raffinose synthase, stachyose synthase); KEGG ath galactinol synthase EC
2.4.1.123 (ath genes); KEGG genes ath:AT4G01970 "stachyose synthase" and ath:AT3G57520 "seed imbibition 2"
(raffinose synthase family); PMID 21421343 abstract. No PathBank entry found.

Counts: reference 3, matched solid 3, matched possible 0, missing 0, wrong solid 2.

- Matched: r1 galactinol synthase, r2 and r9 raffinose synthase, r3 and r10 stachyose synthase (paper extract; r9
  and r10 also from Plant Reactome).
- Extra: r14 UDP-glucose to UDP-galactose (search loop, R00291), feeds galactinol synthase.
- Wrong enzyme: r10 stachyose synthase names AT3G57520 (from Plant Reactome); KEGG names AT4G01970 as the stachyose
  synthase.
- Wrong solid: r5 raffinose to sucrose + galactose (alpha-galactosidase breakdown, paper extract PMID 36762861, rice
  paper); r7 "raffinose to stachyose + raffinose" (paper extract PMID 36762861) is not balanced; the
  galactinol-free transfer is 2 raffinose to stachyose + sucrose.
- Possible: r4 and r6 are breakdown steps; r15 sucrose synthase is real but not needed.

Drawing faults: R7 draws raffinose as its own product. R2/R9 and R3/R10 are each drawn twice, in two lanes.

## Row 55. Linamarin biosynthesis, Arabidopsis thaliana. Status: ok, only possible steps

References: KEGG map00460: R08663 Val to (E)-2-methylpropanal oxime (EC 1.14.14.38), R10034 (E) to (Z) oxime,
R10038 (Z) oxime to acetone cyanohydrin, R03625 acetone cyanohydrin to linamarin (EC 2.4.1.63). None of these ECs has
an ath gene; linamarin is a cassava and Lotus compound. No PathBank entry found.

Counts: reference 4, matched solid 0, matched possible 3, missing 1, wrong solid 0.

- Possible confirmed: r2 CYP79 step, r3 oxime to acetone cyanohydrin, r1 UGT step. Dashed is right for Arabidopsis.
- Missing: the (E) to (Z) oxime isomerization (R10034).

Drawing faults: (E) and (Z) oxime are unconnected nodes, a visible gap. The hemoprotein reductase pair is drawn as
main molecules, not as side molecules.

## Row 56. Phytol biosynthesis, Arabidopsis thaliana. Status: ok

References: KEGG C01389 reactions: R05618 chlorophyll a to chlorophyllide a + phytol and R09068 chlorophyll b to
chlorophyllide b + phytol (EC 3.1.1.14, ath genes); PMID 19304936 abstract (pheophytinase PPH dephytylates
pheophytin in senescence; chlorophyllase is not essential); PMID 27920339 abstract (CLD1 dephytylates chlorophyll
during turnover). No PathBank entry found.

Counts: reference 3, matched solid 2, matched possible 0, missing 1, wrong solid 0.

- Matched: r1 chlorophyll a dephytylation, r2 chlorophyll b dephytylation (search loop, KEGG).
- Missing: pheophytin a to pheophorbide a + phytol (PPH), the main senescence source of phytol.
- Enzyme note: both steps name chlorophyllase only. CLD1 (turnover) is the Arabidopsis enzyme in PMID 27920339.

Drawing faults: none.

## Row 57. Phenylacetic acid biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: PMID 27808586 abstract (Phe to phenylpyruvate to PAA by TAA1-like and YUCCA-like steps, debated);
PMID 30197652 abstract (benzyl cyanide to PAA by NIT1 to NIT3); PMID 30169882 abstract (phenylacetamide to PAA when
iaaM is induced); KEGG R13779 and R13795 (benzylglucosinolate to phenylacetonitrile, ath genes). No Arabidopsis
PathBank entry (PW124606 is human).

Counts: reference 4, matched solid 3, matched possible 1, missing 0, wrong solid 4.

- Matched: r12 phenylpyruvate to PAA (YUCCA, paper extract), r13 phenylacetonitrile to PAA (nitrilase, paper
  extract), r3 benzylglucosinolate to phenylacetonitrile (paper extract; r16 and r17 are the KEGG split of r3).
- Possible confirmed: r15 Phe to phenylpyruvate (could be solid; the EC given, 2.6.1.58, is not in ath; TAA1-type
  aminotransferases are the candidates).
- Wrong solid (IAA, not PAA; neighbour, paper extract): r5 Trp to IPyA, r6 IPyA to IAA, r9 IAN to IAA, r11 IAM to IAA.
- Possible: r14 phenylacetamide to PAA is supported only in iaaM-induced plants (PMID 30169882). r18, r19
  phenylacetaldehyde route has ECs not in ath. r1, r2 (other glucosinolate products) and r7, r8, r10 (IAA) are wrong.

Drawing faults: lanes are named "In planta" and "In vitro", which are not places. PAA is drawn three times.

## Row 58. Spermine biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: Plant Reactome R-ATH-1119447 and R-ATH-1119304 (ADC, agmatine deiminase, N-carbamoylputrescine
amidase), R-ATH-1119343 (spermidine synthase), R-ATH-1119317 (spermine synthase); KEGG M00133 and R00178 (SAMDC).
KEGG has no ath gene for EC 4.1.1.17 (ODC) or 3.5.3.11 (agmatinase). PathBank PW000037 is human (not used).

Counts: reference 6, matched solid 4, matched possible 0, missing 2, wrong solid 12.

- Matched: r10 Arg to putrescine (a lump of ADC + ADI + NLP1, paper extract), r4 and r19 SAMDC, r1, r8 and r23
  spermidine synthase, r2, r17 and r18 spermine synthase.
- Missing as single steps: agmatine to N-carbamoylputrescine and N-carbamoylputrescine to putrescine (only inside lump
  r10). r31 Arg to agmatine exists as possible and is confirmed.
- KEGG gap, not an output error: r18 EC 2.5.1.22 is "not in the ath genome" because KEGG files AT5G53120 under
  spermidine synthase.
- Wrong solid:
  - r29 ornithine + urea to arginine, EC 3.5.3.1: arginase backwards (KEGG connect, direction turned).
  - r30 3-aminopropanal + NH3 + H2O2 to 1,3-diaminopropane, EC 1.4.3.21: amine oxidase backwards (KEGG connect,
    direction turned).
  - r11 ornithine to putrescine (ODC; not in Arabidopsis; enzyme given is O23141, the same UniProt as ADC in r10;
    paper extract PMID 42989511).
  - Breakdown and conjugation, paper extract: r5 tSpm to Spd, r9 Spd to Put (PAO back-conversion), r12 to r16
    acetylation by NATA1 and NATA2.
  - r3 Spd to thermospermine (a different product; paper extract).
  - r25 Spd to 1,3-diaminopropane + 4-aminobutanal (terminal PAO breakdown; search loop R01914).
- Possible: r21 ODC and r32 agmatinase are wrong for ath. r22, r26, r27 are breakdown. r24 copies r18; r28 copies r3.

Drawing faults: ornithine is two nodes ("L-ornithine" with a non-ASCII hyphen and "L-Ornithine"). The main chain is
lost in a tangle of acetylation and breakdown steps.

## Row 59. Hexenal biosynthesis, Arabidopsis thaliana. Status: ok, only possible steps

References: KEGG map00592: R07869 alpha-linolenate to 13(S)-HPOT (EC 1.13.11.12, ath genes), R07870 13(S)-HPOT to
3-hexenal + 12-oxo-dodecenoate (hydroperoxide lyase, CYP74B2); PMID 16258015 abstract (Col-0 CYP74B2 is truncated
and makes almost no hexenal; Ler is functional). No PathBank entry found.

Counts: reference 2, matched solid 0, matched possible 0, missing 2, wrong solid 0.

- Missing: 13-LOX step and HPL step.
- Possible wrong: r1 (Z)-3-hexenyl acetate to (Z)-3-hexenol (CXE12). It makes hexenol from an ester, downstream of
  hexenal.
- No paper was used, yet the status is ok.

Drawing faults: none.

## Row 60. Hydroxyacetic acid (glycolate) biosynthesis, Arabidopsis thaliana. Status: abstract_only

References: Plant Reactome R-ATH-1119312 "Photorespiration" (R-ATH-1120095 RuBP + O2 to 3PG + 2-phosphoglycolate,
R-ATH-8987489 2-phosphoglycolate to glycolate); KEGG R03140 and R01334 (ath genes) and R00465 glyoxylate to glycolate
(EC 1.1.1.79, ath gene). PathBank PW000827 and PW002021 are bacterial glycolate breakdown.

Counts: reference 3, matched solid 3, matched possible 0, missing 0, wrong solid 12.

- Matched: r1 Rubisco oxygenation (paper extract, neighbour), r10 and r15 phosphoglycolate phosphatase, r5
  glyoxylate to glycolate (GLYR1).
- Wrong solid:
  - KEGG connect: r27 3-PGA to RuBP with EC 4.1.1.39 (Rubisco backwards, direction turned), r28 3-PGA to GAP with
    EC 1.2.1.9 (non-phosphorylating GAPDH backwards, direction turned), r29 pyruvate to PEP with EC 2.7.1.40
    (pyruvate kinase in KEGG's written direction, against the cell's direction), r30 oxaloacetate to pyruvate (EC
    1.1.1.40, malic enzyme side activity).
  - Paper extract: r2 2-phosphoglycolate to 3-PGA (lump of the photorespiratory cycle, downstream), r3 hydroxypyruvate
    to glycerate, r4 GAP to DHAP, r6 succinic semialdehyde to GHB, r11 glycolate to glyoxylate (glycolate use),
    r12 o-dianisidine + H2O2 (the colour assay reaction from the phosphoglycolate phosphatase method paper), r13 PEP to
    oxaloacetate and r14 glycolate to acetyl-CoA (engineered dual-cycle, PMID 40934316).
- Possible: r16, r18, r19, r20 are copies; r7, r8 photorespiration downstream; r21 to r26 glycine to glyoxylate
  (reverse of photorespiration), four with ECs not in ath.

Drawing faults: "Calvin-Benson cycle" is used as a compartment box. The first step R1 (Rubisco oxygenation) is drawn
faded as a neighbour step. The EC 2.7.1.40 box of R29 sits directly under R3, so it reads as R3's enzyme.

---

## Where the wrong solid steps come from

Source tag from `src.py` (first qualifying evidence entry; stated steps by their paper quote, filled steps by the
first database rule). Note wording checked in `slim/t2pw_slim`: the connect rule is `lookup/kegg_link.py`
("which the pathway already has"; with "direction is turned" when `flip` is set, line 136).

### Wrong solid steps (85)

| source | count | rows | examples |
|---|---|---|---|
| paper extract (stated, paper PMID) | 73 | 41, 42, 43, 44, 47, 48, 50, 51, 53, 54, 57, 58, 60 | row 50 r4 ALA synthase (PMID 42714178, Streptomyces, "confirmed" by an unrelated EC); row 60 r12 o-dianisidine assay reaction; row 53 r7 betanidin (betalains, not in ath); row 43 r4 glutathione reductase backwards |
| KEGG rule: connect (`kegg_link`, joins two compounds the pathway has) | 7 | 50, 58, 60 | row 60 r27 Rubisco backwards (R00024), r28 GAPN backwards (R01058); row 58 r29 arginase backwards (R00551), r30 amine oxidase backwards (R03139) |
| agent loop (search loop) | 3 | 42, 51, 58 | row 51 r24 aminopropylcadaverine (R08359); row 58 r25 PAO breakdown (R01914); row 42 r30 indole to benzoxazinoids |
| KEGG rule: on_route | 2 | 43 | row 43 r35, r36 glutathione conjugate breakdown called "on a route to glutathione" |
| KEGG rule: grow, module, bridge, one_sided, spontaneous, class_map, split | 0 | | |
| database fill: Plant Reactome, PlantCyc, Rhea alone | 0 | | (Plant Reactome gave a wrong enzyme on row 54 r10, not a wrong step) |
| unclear | 0 | | |

Within paper extract, 48 of the 73 come from five rows: row 51 (15, cadaverine use and Pip/NHP), row 43 (11), row 58
(9), row 53 (8), row 60 (8).

Wrong direction: 6 solid steps. Five come from KEGG reactions kept or turned the wrong way (row 60 r27, r28, r29; row
58 r29, r30; four of them by the connect rule's flip), and one from a paper step written in KEGG's direction (row 43
r4).

Organism check faults: row 50 r4 (ALA synthase "confirmed in Arabidopsis" through EC 1.4.1.4) and row 58 r11 (ODC
given the ADC UniProt O23141) both passed a check that should have failed.

### Matched solid steps (25), for comparison

One count per matched reference step; the first output step listed in the row section decides.

| source | count | rows |
|---|---|---|
| paper extract | 20 | 42, 43, 44, 50, 51, 53, 54, 57, 58, 60 |
| agent loop (search loop) | 5 | 47, 50, 56 |
| KEGG connect, on_route, module, other KEGG rules; Plant Reactome; PlantCyc | 0 | |

Reading the two together: the connect rule gave 7 wrong and 0 matched steps in this chunk, and 4 of the 7 run
backwards. On_route gave 2 wrong, 0 matched. The search loop is mostly right (5 matched, 3 wrong). Paper extract
gives most of both (20 matched, 73 wrong); the wrong ones follow papers about a neighbouring topic (cytokinins,
betalains, lysine immunity, polyamine acetylation, an engineered CO2 cycle).

---

## Totals

| row | name | status | reference | matched solid | matched possible | missing | wrong solid |
|---|---|---|---|---|---|---|---|
| 41 | Butyl acetate (Malus) | abstract_only | 1 | 0 | 1 | 0 | 3 |
| 42 | Indole (Zea) | abstract_only | 5 | 1 | 0 | 4 | 2 |
| 43 | Glutathione | abstract_only | 2 | 2 | 0 | 0 | 13 |
| 44 | Phenylethylamine (Solanum) | abstract_only | 1 | 1 | 0 | 0 | 1 |
| 45 | Lactose | failed | 1 | 0 | 0 | 1 | 0 |
| 46 | Histamine | ok | 1 | 0 | 1 | 0 | 0 |
| 47 | Adenosine | ok | 3 | 1 | 0 | 2 | 5 |
| 48 | Propanal | abstract_only | 0 | 0 | 0 | 0 | 1 |
| 49 | Butanedione | failed | 2 | 0 | 0 | 2 | 0 |
| 50 | Aminolevulinic acid | abstract_only | 3 | 3 | 0 | 0 | 6 |
| 51 | Cadaverine | abstract_only | 1 | 1 | 0 | 0 | 16 |
| 52 | Dihydroxyphenyl ethanediol | failed | 2 | 0 | 0 | 2 | 0 |
| 53 | DOPA | abstract_only | 1 | 1 | 0 | 0 | 8 |
| 54 | Stachyose | abstract_only | 3 | 3 | 0 | 0 | 2 |
| 55 | Linamarin | ok | 4 | 0 | 3 | 1 | 0 |
| 56 | Phytol | ok | 3 | 2 | 0 | 1 | 0 |
| 57 | Phenylacetic acid | abstract_only | 4 | 3 | 1 | 0 | 4 |
| 58 | Spermine | abstract_only | 6 | 4 | 0 | 2 | 12 |
| 59 | Hexenal | ok | 2 | 0 | 0 | 2 | 0 |
| 60 | Hydroxyacetic acid | abstract_only | 3 | 3 | 0 | 0 | 12 |
| | **total** | | **48** | **25** | **6** | **17** | **85** |

Rows 45, 48, 49, 52 have no plant reference (rows 45, 49, 52 are animal or microbial chemistry; row 48 has no
readable source). Rows 46, 51, 53, 55 match steps for which KEGG lists no Arabidopsis gene.

## Three most common causes of wrong or missing steps

1. **Paper extract follows papers about a neighbouring topic.** Steps that use, break down or conjugate the product,
   or belong to another product of the same enzyme, are made solid from the paper. 73 of 85 wrong solid steps.
   Rows 41, 43, 47, 48, 50, 51, 53, 54, 57, 58, 60.
2. **No usable paper, so the core steps never appear.** Three runs failed with no paper (45, 49, 52), row 59 finished
   with no paper and no step, and the abstract-only rows miss upstream or main-route steps that no rule added
   (42 the four Trp-branch steps, 47 SAH hydrolase, 56 pheophytinase, 58 ADI and NLP1). Rows 42, 45, 47, 49, 52,
   56, 58, 59.
3. **KEGG reactions placed in the wrong direction or off the route by the connect rule.** `kegg_link` joins any two
   compounds the pathway already has and turns the reaction to match the stated steps, which runs irreversible
   enzymes backwards (Rubisco, GAPN, arginase, amine oxidase) and adds TCA and glycolysis steps. All 7 of its steps
   here are wrong. Rows 50, 58, 60 (and the same KEGG-direction fault in a paper step, row 43 r4).
