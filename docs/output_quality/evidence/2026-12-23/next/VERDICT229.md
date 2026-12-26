# Verdict, job 229: REQUEST CHANGES. Do not merge. The marks are missed; the brief's answer is "no".

Reviewed: 77417799 and eca22ad9 on d6be88b5. Runs: C:/t/fast/j229/base and after, 14 rows, one run per side.
Labels: labels.json (one line per step, with record), written before they were counted. Scripts: diff.py, look.py, rec.py, prior.py, tally.py, count.py, names.py, fail.py.

## Marks

| Mark | Needed | Strict labels | Every doubt read for the change | Without what could be chance |
|---|---|---|---|---|
| right gained minus right lost | at least 5 | 6 - 6 = 0, missed | 8 - 5 = 3, missed | 3 - 3 = 0, missed |
| right lost, not replaced | at most 2 | 6, missed | 5, missed | 3, missed |
| wrong or loose gained | 1 per 4 right | 6, allowed 1, missed | 4, allowed 2, missed | 5, allowed 0, missed |

"Every doubt": the CRAT step of dev24_104 and the NAD step of dev24_113 count as right, AtPUMY as a repeat, the two nanQ steps as one.

All solid lines by name: 36 gained (6 right, 6 real but another pathway of which 1 loose, 19 repeats, 5 wrong), 25 lost (all right; 19 replaced by another solid step, 6 not).
17 of the repeats are the same record under another compound name.
Solid steps 70 to 81, dashed 55 to 166 (reactions only).

## Paper or chance

Compared with earlier saved runs of the same rows (prior.txt; many are replays of the same model replies, so these are not independent runs).

- Tied to the paper, lost: ACADM (solid in 112 of 114 runs with no paper, in 0 of 2 with one), nanA (solid in 101 of 119 with no paper, dashed in both runs with one), ceramide synthase (cause traced, below).
- Tied to the paper, gained right: carnitine acetyltransferase in dev24_103, RutD, phytanate-CoA ligase (solid in 5 of 101 without a paper, 2 of 2 with).
- Tied to the paper, gained wrong or loose: five of six. The sixth, the NAD step of dev24_113, was solid in 96 of 107 earlier runs with no paper, though not in the base run.
- Could be chance, lost: nanM and both nanQ steps (solid in 1 of 119 runs with no paper).
- Could be chance, gained: garL (absent from the job 162 paper run too), glycerol dehydrogenase and the quinone step (each solid in 8 of 107 runs with no paper).
- The after runs of dev24_103, fresh24_213 and set32_s_phytanic made 1 live model call each. They mostly replay job 162's replies, so they do not confirm it.

## Findings that block

1. HIGH. A paper still pushes out right steps, so the ground for the rerun (job 165 stopped the loss) does not hold.
   - dev24_101: the second loop finds ACADM and 4 more steps, all solid (after/runs/dev24_101/nopaper/pathway.json, r1 to r5). In the run's own pathway.json they are r12 to r16, all dashed for "no link". Solid 1 to 0.
   - fresh24_218: nanA (RHEA:23296) goes from solid to dashed for "no link". No second loop ran: llm/agent_free.py `wanted` asks for no database step, and the row had some.
   - w02: ceramide synthase (KEGG R06517) was added by module M00099 in the base run. In the after run the paper's dashed copy matches that module step, so notes.md line 106 says none is missing.
   - Smallest fix: none inside this job. Drop the change.
2. HIGH. Wrong steps get in and reach the SBML. search.py `loose_queries` asks for the words anywhere in the abstract, and the judge passed papers on another subject:
   - dev24_113 (glycerol): phospholipid regulation, a galactosylglycerol process, a phosphatase. fresh24_213 (uracil breakdown): two pseudouridine papers, one on thiouracil. fresh24_218 (breakdown): one on UDP-GlcNAc synthesis, one on making sialic acid.
   - These three rows give 5 of the 6 wrong or loose steps. The sixth is chlorophyll in the human phytanic row.
3. HIGH, report. steps.txt was to hold every solid step. report.py line 36 counts only scope "core" (`r.get("scope") == "core"`).
   - Left out, although solid and in the SBML: the lost nanA step, and the gained wrong steps RHEA:42760 (dev24_113), RHEA:38011 (chlorophyll) and RHEA:18337 (AtPUMY). None of these records is in steps.txt or RESULT.md.
   - So "solid 64 to 75, 21 gained, 10 lost" is a count of core steps, and ERRORS A155 (eca22ad9) repeats it as solid. The real count is 70 to 81. Fix the ERRORS row if it is kept.

## Notes

- The rule is the same text as job 162's `loose_queries` (byte compare). Nothing in it names a pathway, compound or id.
- Punctuation stays on the words: w02 asked for "metabolism:" and a name with brackets asks for "(from" and "glycine)" (names.py).
- "and" is split anywhere in the name: "Biosynthesis of heme and chlorophyll" asks "Biosynthesis of heme" OR "chlorophyll" with no process word. w03 shows the same.
- Failed lookup, run by me (fail.py): for "Lysine degradation", which has papers, the word search also starts when both exact-name queries fail, and judges 30 more abstracts (30 to 60). The code reads an outage as "nobody writes this name". Reasons are written, so it is not silent.
- Cost of a miss: fresh24_210 judged 50 abstracts and dev24_120 30 more, and kept none.
- The nanE step of the after run also carries P0A6K1, which UniProt names as diaminopimelate epimerase. The paper's word "epimerase" was matched by name.
- The two pseudouridine steps in the E. coli row carry Arabidopsis enzymes.

## Size, rules, tests

- t2pw_slim/ +39 -3, tests/ +25 -0, ERRORS.md +1 -1. search.py 360 lines. All of it can go; only `_passed` (one helper for two equal lines) is worth keeping, and not on its own.
- No t2pw import, no environment read, no mock, files inside the brief. tests/unit: 688 passed, 0 survivors. The tests cover the query text only, not the condition in find_papers.

## Coder's report against my numbers

- Agree: 1 to 10 rows with a paper, the 22 kept papers, no database failure except hmdb, 688 tests, line counts, base and after trees at the right commits.
- Differ: solid counts and the step list (finding 3).
- The report says honestly that no step is judged, that w06, w08 and w10 were not run, and that it once listed file names of closed test folders.
- Left out: what ACADM's loss means for job 165, the second loop not running in three rows, off-subject papers, replayed replies.

## Not checked

- backed.py and the known-step count were not rerun; they do not decide.
- KEGG was read from the cache only. Rhea and UniProt were read live, one request at a time.
- Papers were read only as far as the run saved them. I did not judge dashed steps.
- No live rows were run. One run per side cannot settle the steps marked as possible chance; no reading of them reaches the marks.

## Not proven

- That the loss would stay if the second loop ran for every row with a paper.

## For the product owner

- Nothing needs a ruling: the brief says a miss settles this as "no" and the phrase is not worked on again with this fallback.
- For information: finding 1 also touches rows that find a paper today. ACADM and nanA show that a kept paper can still turn a solid database step dashed.

## Every step

### Lost

| Row | Step | Label | Replaced | Cause | Record |
|---|---|---|---|---|---|
| dev24_101 | medium-chain acyl-CoA + oxidized ETF -> medium-chain (2E)-enoyl-CoA + reduced ETF (ACADM) | right | no | paper | RHEA:14477 EC 1.3.8.7; UniProt P11310 (human, mitochondrion, first step of beta-oxidation). Dashed in the after run: 'no link' |
| dev24_113 | glycerol + ATP -> sn-glycerol 3-phosphate + ADP (named sn-glycerol 3-phosphate) | right | yes | name only | RHEA:21644, same record in the gained copy |
| fresh24_213 | uracil + FMNH2 + NADH + O2 -> (Z)-3-ureidoacrylate (RutA) | right | yes | chance possible | RHEA:31587, UniProt P75898. KEGG R09936 (same enzyme, peracid form) stays solid |
| fresh24_213 | (Z)-3-ureidoacrylate + H2O -> aminoacrylate + NH3 + CO2 (RutB) | right | yes | chance possible | RHEA:42624, UniProt P75897. KEGG R09947 (same enzyme, peracid form) stays solid |
| fresh24_213 | Uracil + FMNH2 + O2 -> ureidoacrylate peracid (named Uracil) | right | yes | name only | KEGG R09936, module M00939; same record in the gained copy |
| fresh24_218 | aceneuramate -> N-acetyl-D-mannosamine + pyruvate (nanA) | right | no | paper | RHEA:23296, UniProt P0A6L4 pathway line: N-acetylneuraminate degradation step 1/5. Dashed in the after run: 'no link' |
| fresh24_218 | N-acetyl-alpha-neuraminate -> N-acetyl-beta-neuraminate (nanM) | right | no | chance possible | RHEA:25233, UniProt P39371 |
| fresh24_218 | N-acetyl-beta-neuraminate -> aceneuramate (nanQ) | right | no | chance possible | RHEA:67740, UniProt P45424 (opens the ring for NanA) |
| fresh24_218 | N-acetyl-alpha-neuraminate -> aceneuramate (nanQ) | right | no | chance possible | RHEA:67736, UniProt P45424 |
| fresh24_218 | N-acetyl-D-mannosamine + ATP -> N-acetyl-D-mannosamine 6-phosphate (nanK) | right | yes | name only | RHEA:25253, same record in the gained copy |
| fresh24_218 | N-acetyl-D-mannosamine 6-phosphate -> N-acetyl-D-glucosamine 6-phosphate (nanE) | right | yes | name only | RHEA:25257, same record in the gained copy |
| w02 | sphinganine + acyl-CoA -> dihydroceramide + CoA (ceramide synthases) | right | no | paper | KEGG R06517, modules M00094 and M00099, hsa genes for EC 2.3.1.291. The paper's own dashed copy now fills its place in M00099 |
| w02 | 3-Dehydrosphinganine + H+ + NADPH -> NADP+ + Sphinganine | right | yes | name only | R02978, RHEA:22640, same record in the gained copy |
| w02 | ATP + Sphinganine -> ADP + H+ + Sphinganine 1-phosphate | right | yes | name only | R02976, RHEA:15465, same record in the gained copy |
| w02 | H2O + N-Acylsphingosine -> Fatty acid + Sphingosine | right | yes | name only | R01494, RHEA:20856, same record in the gained copy |
| w02 | Acyl-CoA + Sphingosine -> CoA + N-Acylsphingosine | right | yes | name only | R01496, same record in the gained copy |
| w02 | ATP + N-Acylsphingosine -> ADP + Ceramide 1-phosphate | right | yes | name only | R01495, same record in the gained copy |
| w02 | N-Acylsphingosine + UDP-glucose -> Glucosylceramide + UDP | right | yes | name only | R01497, same record in the gained copy |
| w02 | Glucosylceramide + H2O -> D-Glucose + N-Acylsphingosine | right | yes | name only | R01498, same record in the gained copy |
| w02 | ATP + Sphingosine -> ADP + H+ + Sphingosine 1-phosphate | right | yes | name only | R01926, RHEA:35847, same record in the gained copy |
| w02 | Sphingosine + UDP-alpha-D-galactose -> H+ + Psychosine + UDP | right | yes | name only | R01928, RHEA:19485, same record in the gained copy |
| w02 | H2O + Sphingomyelin -> Choline phosphate + N-Acylsphingosine | right | yes | name only | R02541, same record in the gained copy |
| w02 | Glucosylceramide + UDP-alpha-D-galactose -> Lactosylceramide + UDP | right | yes | name only | R03354, same record in the gained copy |
| w02 | H2O + Lactosylceramide -> D-Galactose + Glucosylceramide | right | yes | name only | R03355, same record in the gained copy |
| w02 | Sphingosine 1-phosphate -> Ethanolamine phosphate + Hexadecenal | right | yes | name only | R06516, same record in the gained copy |

### Gained

| Row | Step | Label | Loose | Cause | Record |
|---|---|---|---|---|---|
| dev24_103 | acetyl-CoA + L-carnitine -> O-acetylcarnitine + CoA | right | no | paper | KEGG R02396, hsa:1384 for EC 2.3.1.7; UniProt P43155 left to right |
| dev24_104 | acetyl-CoA + L-carnitine -> O-acetyl-(R)-carnitine + CoA (CRAT) | other pathway | no | paper | RHEA:21136, UniProt P43155. Handles the end product acetyl-CoA; no fatty acid is oxidised. Lenient reading: right |
| dev24_113 | phosphatidylglycerol phosphate + H2O -> phosphatidylglycerol + phosphate (PgpA) | other pathway | yes | paper | RHEA:16725; UniProt P18200 pathway line: phosphatidylglycerol biosynthesis. No solid step makes or uses either compound |
| dev24_113 | acyl-ACP + glycerol-3-phosphate -> 1-acyl-sn-glycerol 3-phosphate + ACP (PlsB) | other pathway | no | paper | KEGG R09380, eco:b4041; UniProt P0A7A7 pathway line: CDP-diacylglycerol biosynthesis. Joined through glycerol-3-phosphate |
| dev24_113 | acyl-ACP + 1-acyl-sn-glycerol 3-phosphate -> phosphatidate + ACP (PlsC) | other pathway | no | paper | KEGG R09381, eco:b3018; UniProt P26647 pathway line: CDP-diacylglycerol biosynthesis. Joined through the PlsB step |
| dev24_113 | glycerol + ATP -> glycerol-3-phosphate + ADP (glpK) | repeat | no | name only | RHEA:21644, KEGG R00847; the base run has it |
| dev24_113 | glycerol-3-phosphate -> dihydroxyacetone phosphate + quinol (no quinone in) | repeat | no | chance possible | RHEA:18977, the same record as the step above, one input missing |
| dev24_113 | glycerol + NAD+ -> dihydroxyacetone + NADH (gldA) | right | no | chance possible | RHEA:13769, eco:b3945 for EC 1.1.1.6, UniProt P0A9S5 |
| dev24_113 | glycerol-3-phosphate + quinone -> dihydroxyacetone phosphate + quinol (glpD) | right | no | chance possible | KEGG R00849, RHEA:18977, eco:b3426 b2241 b2242 for EC 1.1.5.3, UniProt P13035. Dashed in the base run |
| dev24_113 | glycerol-3-phosphate + NAD+ -> dihydroxyacetone phosphate + NADH, EC 1.1.1.8 | wrong | no | chance possible | RHEA:11092; UniProt P0A6S7 (gpsA) runs right to left, the oxidation only in vitro; KEGG has no eco gene for EC 1.1.1.8. The paper names no NAD. Lenient reading: right |
| dev24_113 | D-glyceraldehyde 3-phosphate + NAD+ + H2O -> 3-phosphoglycerate + NADH | wrong | yes | paper | RHEA:42760 is EC 1.2.1.90; KEGG has no eco gene for it (cached answer empty). A lumped paper line took this record |
| dev24_118 | 5-dehydro-4-deoxy-D-glucarate -> 2-hydroxy-3-oxopropanoate + pyruvate (garL) | right | no | chance possible | RHEA:27726, UniProt P23522 pathway line: galactarate degradation step 2/3 |
| fresh24_213 | pseudouridine + ATP -> psi-UMP + ADP (AtPUKI) | other pathway | no | paper | RHEA:22448, eco:b2166 for EC 2.7.1.83, UniProt P30235. Pseudouridine breakdown. One of its two enzymes is a plant one |
| fresh24_213 | psi-UMP <=> uracil + ribose 5-phosphate (PsuG) | other pathway | no | paper | KEGG R01055, eco:b2165, UniProt P33025: pseudouridine degradation. Joined through uracil |
| fresh24_213 | uracil + FMNH2 + O2 -> ureidoacrylate peracid (named uracil) | repeat | no | name only | KEGG R09936; the base run has it |
| fresh24_213 | carbamate + H+ -> NH3 + CO2 (RutD) | right | no | paper | RHEA:15649, UniProt P75895 (pyrimidine catabolism, may also be spontaneous) |
| fresh24_213 | psi-UMP + H2O -> uracil + ribose 5-phosphate (AtPUMY) | wrong | no | paper | RHEA:18337. The only enzyme is an Arabidopsis one in an E. coli row, and it doubles the PsuG step. Lenient reading: repeat |
| fresh24_218 | N-acetyl-D-mannosamine + ATP -> N-acetylmannosamine 6-phosphate (nanK) | repeat | no | name only | RHEA:25253; the base run has it |
| fresh24_218 | N-acetylmannosamine 6-phosphate -> N-acetyl-D-glucosamine 6-phosphate (nanE) | repeat | no | name only | RHEA:25257; the base run has it. The copy also carries P0A6K1, which UniProt names DapF, diaminopimelate epimerase |
| fresh24_218 | N-acetyl-D-mannosamine + pyruvate -> N-acetylneuraminic acid (aldolase) | wrong | no | paper | KEGG R01811 is written the other way; UniProt P0A6L4: breakdown is step 1/5 of the degradation. The paper makes sialic acid on engineered beads |
| set32_s_phytanic | phytanic acid + ATP + CoA -> phytanoyl-CoA + AMP + diphosphate (SLC27A2) | right | no | paper | RHEA:21380 EC 6.2.1.24, UniProt O14975. Dashed in the base run |
| set32_s_phytanic | chlorophyll + H2O -> phytol + H+ | wrong | yes | paper | RHEA:38011 is EC 3.1.1.14; KEGG has no hsa gene for it (cached answer empty). The paper gives it to gut bacteria of cattle |
| w02 | ceramide -> sphingosine (ceramidases) | repeat | no | paper | KEGG R01493; R01494 (same enzyme, EC 3.5.1.23) is solid on both sides |
| w02 | 3-Dehydrosphinganine + H+ + NADPH -> NADP+ + dihydrosphingosine | repeat | no | name only | R02978, RHEA:22640, the base run has it |
| w02 | ATP + dihydrosphingosine -> ADP + H+ + Sphinganine 1-phosphate | repeat | no | name only | R02976, RHEA:15465, the base run has it |
| w02 | H2O + N-Acylsphingosine -> Fatty acid + sphingosine | repeat | no | name only | R01494, RHEA:20856, the base run has it |
| w02 | Acyl-CoA + sphingosine -> CoA + N-Acylsphingosine | repeat | no | name only | R01496, the base run has it |
| w02 | ATP + N-Acylsphingosine -> ADP + ceramide 1-phosphate | repeat | no | name only | R01495, the base run has it |
| w02 | N-Acylsphingosine + UDP-glucose -> UDP + glucosylceramide | repeat | no | name only | R01497, the base run has it |
| w02 | H2O + glucosylceramide -> D-Glucose + N-Acylsphingosine | repeat | no | name only | R01498, the base run has it |
| w02 | ATP + sphingosine -> ADP + H+ + sphingosine 1-phosphate | repeat | no | name only | R01926, RHEA:35847, the base run has it |
| w02 | UDP-alpha-D-galactose + sphingosine -> H+ + Psychosine + UDP | repeat | no | name only | R01928, RHEA:19485, the base run has it |
| w02 | H2O + SM -> Choline phosphate + N-Acylsphingosine | repeat | no | name only | R02541, the base run has it |
| w02 | UDP-alpha-D-galactose + glucosylceramide -> Lactosylceramide + UDP | repeat | no | name only | R03354, the base run has it |
| w02 | H2O + Lactosylceramide -> D-Galactose + glucosylceramide | repeat | no | name only | R03355, the base run has it |
| w02 | sphingosine 1-phosphate -> Ethanolamine phosphate + Hexadecenal | repeat | no | name only | R06516, the base run has it |
