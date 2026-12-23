# Hand check of 60 random solid steps and tonight's changed steps

Frozen commit a2240fe7 against baseline 6a05e6de. Records read: KEGG, Rhea, UniProt, Reactome, cache first. No KEGG 403.
No model calls. No repo file changed. No hold folder opened. Two labels are judgement: S50 and C59.

## Counts

| Set | Right | Wrong | Unclear | Total |
|---|---|---|---|---|
| Sample S1 to S30 (PathBank rows) | 18 | 11 | 1 | 30 |
| Sample S31 to S60 (the rest) | 22 | 7 | 1 | 30 |
| **Sample, all** | **40** | **18** | **2** | **60** |

- Backed score by hand: 40 of 60 (67%). With 60 steps the 95% range is about 54% to 77%.
- By source: paper only 3 right of 15. Database only 34 right of 41. Paper plus database 3 right of 4.
- S14 and S27 are true as net conversions but name an enzyme that does one part. If lumps count as right: 42 of 60.
- S22 and S31 are summary steps. The code draws their sub-steps instead.
- Of the 40 right steps, 4 lack a substrate or product (S23, S33, S45, S53) and 4 are copies of another solid step (S3, S28, S32, S33).

| changes.txt (68 lines) | Count |
|---|---|
| Only a name, id or charge form changed | 21 (6 NEW, 15 GONE) |
| True NEW | 30: 25 right, 4 wrong, 1 unclear |
| True GONE | 17: 15 good riddance, 1 right step lost, 1 judgement call |

- Of the 4 wrong NEW steps, 2 are the known backwards ones (C2, C48). The other 2 are new (C60, C61).
- Of the 25 right NEW steps, 2 copy a step that was already solid (C8, C49).
- The right step lost is C50. It is the other half of the known fault C48.

## Sample

| Step | Row and id | Verdict | Reason and record read |
|---|---|---|---|
| S1 | pb36_34 r13 | RIGHT | R03199, RHEA:14621, P38604 ERG7 |
| S2 | pb36_30 r26 | WRONG: pathway | Real (R05553, P28305 pabC), but R05553 is on the folate map rn00790, not enterobactin |
| S3 | pb36_32 r12 | RIGHT | R03231, P12995 bioA. Copy of S28 |
| S4 | pb36_34 r3 | WRONG: pathway, organism | Betulinic acid made by added plant enzymes in an engineered yeast (PMID 42849626) |
| S5 | pb36_32 r6 | WRONG: not a reaction | One inner stage of BioF. P12998 gives the whole reaction |
| S6 | pb36_23 r18 | RIGHT | R08392. Q6V0L0 CYP26C1 has RHEA:51984 |
| S7 | pb36_26 r18 | RIGHT | R00424, P30793 GCH1. KEGG H00167 lists GCH1 for this disease |
| S8 | pb36_34 r6 | RIGHT | R04427, RHEA:21128, P25087 ERG6 |
| S9 | pb36_26 r4 | WRONG: organism | The paper passage is about bacteria. No reviewed human entry for EC 1.3.1.12 or 1.3.1.13 |
| S10 | pb36_26 r5 | WRONG: organism, direction | Same bacterial passage. Human TAT P17735 breaks tyrosine down |
| S11 | pb36_32 r4 | WRONG: not a reaction | One inner stage of BioD. P13000, RHEA:15805 is the whole reaction |
| S12 | pb36_23 r14 | RIGHT | R08388, Q16518 RPE65, RHEA:31771 |
| S13 | pb36_21 r4 | UNCLEAR | The paper reports it. Q9UJ70 NAGK does not list this substrate. Product has no id, ADP missing |
| S14 | pb36_34 r1 | WRONG: enzyme | Many steps drawn as one. P10614 ERG11 does only the first (RHEA:25286) |
| S15 | pb36_23 r19 | RIGHT | R11952, Q4G0S4 CYP27C1, RHEA:50292 |
| S16 | pb36_26 r2 | RIGHT | RHEA:20273, P00439 PAH. EC is empty |
| S17 | pb36_34 r4 | WRONG: pathway, organism | Mogrol made by added plant enzymes, same paper as S4 |
| S18 | pb36_30 r18 | RIGHT | R01714, RHEA:21020. Upstream supply of chorismate |
| S19 | pb36_23 r5 | RIGHT | R02366, O75907 DGAT1, RHEA:11488 |
| S20 | pb36_34 r11 | RIGHT | R02872, RHEA:22232. Yeast enzyme is P29704 ERG9, filed under EC 2.5.1.21 |
| S21 | pb36_23 r3 | RIGHT | R02124, P40394 ADH7, RHEA:21284 |
| S22 | pb36_30 r11 | WRONG: pathway | Folate branch. The step's own scope note says it is another pathway's |
| S23 | pb36_21 r1 | RIGHT | Q9UJ70, RHEA:17417. ADP missing, product has no id |
| S24 | pb36_30 r25 | WRONG: pathway, inputs | Folate branch: it only feeds S2. Has both ammonia (R05552) and glutamine (RHEA:11672), one too many |
| S25 | pb36_23 r10 | RIGHT | R08381, Q6E213 AWAT2, RHEA:77767 |
| S26 | pb36_21 r64 | RIGHT | R00418, Q14376 GALE. UniProt puts this activity under EC 5.1.3.7, the step says 5.1.3.2 |
| S27 | pb36_30 r8 | WRONG: enzyme, record | EntC does only the first part. R01505 starts from dihydro-DHB, not chorismate |
| S28 | pb36_32 r41 | RIGHT | R03231. Copy of S3 |
| S29 | pb36_26 r19 | RIGHT | R04286, Q03393 PTS. H00167 lists PTS |
| S30 | pb36_34 r5 | RIGHT | RHEA:46560, P32353 ERG3 |
| S31 | dev24_107 r12 | WRONG: not a reaction | Nitrite to nitrite |
| S32 | set32_s_ketone r27 | RIGHT | R01357, RHEA:16117. Copy of r20 |
| S33 | pb36_1 r7 | RIGHT | P04075 ALDOA, RHEA:14729. DHAP missing, no ids, copy of r66 |
| S34 | fresh24_203 r29 | WRONG: compound id | Reaction is right (P30520, RHEA:15753), but Pi carries CHEBI:53806, phenyl isocyanate |
| S35 | pb36_17 r27 | WRONG: substrate for human | R01503 uses CDP-ethanolamine. Its Rhea form RHEA:45892 has only a fly entry (O77475). Human enzymes use phosphatidylethanolamine, RHEA:36079 |
| S36 | set32_s_carotenoid r6 | RIGHT | R02065, P37271 PSY1, RHEA:22296 |
| S37 | pb36_5 r57 | RIGHT | R01127, RHEA:18445, module M00048 runs this way |
| S38 | fresh24_215 r34 | WRONG: product for organism | R02110 writes starch. P07762 GlgB makes glycogen in E. coli |
| S39 | pb36_17 r76 | WRONG: compound | R-HSA-428185 says "sphingoid base" to dihydroceramide. The step says sphingosine |
| S40 | set32_s_carotenoid r13 | RIGHT | R04801, RHEA:67976, Q38933 |
| S41 | pb36_17 r82 | WRONG: compound | R-HSA-6785933 names a generic ceramide. The step says dihydroceramide |
| S42 | pb36_7 r8 | RIGHT | R02521, RHEA:16189 |
| S43 | dev24_106 r43 | RIGHT | R10634, Q96EB6 SIRT1, RHEA:43636 |
| S44 | pb36_5 r96 | RIGHT | R04208, P22102 GART, RHEA:23032 |
| S45 | dev24_106 r14 | RIGHT | Q4G0N4 NADK2 says it can use polyphosphate. The leftover polyphosphate is missing |
| S46 | pb36_8 r27 | RIGHT | R02910, O95050 INMT |
| S47 | set32_s_b6 r38 | RIGHT | R00173, RHEA:20533, Q96GD0 PDXP |
| S48 | dev24_123 r13 | UNCLEAR | R03438 and RHEA:23992 are real. No reviewed yeast entry for EC 2.3.1.63. Q08548 ALE1 only says it prefers acyl to alkyl |
| S49 | set32_s_gibberellin r7 | RIGHT | R06295, O23051 KAO1. KEGG has 2 H2O |
| S50 | pb36_12 r16 | WRONG: pathway (judgement) | Protein synthesis. R03654 also needs ATP, which is missing |
| S51 | pb36_13 r4 | RIGHT | R02872, R-HSA-191402, P37268 FDFT1 |
| S52 | dev24_107 r43 | RIGHT | R01992 on rn00330, Q96KN2 CNDP1, RHEA:59572 |
| S53 | set32_s_spermidine r6 | RIGHT | RHEA:25812, Q6QHF9. H2O2 missing |
| S54 | dev24_112 r25 | RIGHT | R-HSA-2408500 |
| S55 | pb36_5 r98 | RIGHT | R04325, P22102 GART, RHEA:15053 |
| S56 | pb36_13 r25 | RIGHT | R-HSA-191303 |
| S57 | pb36_13 r20 | RIGHT | R-HSA-191380 |
| S58 | pb36_5 r6 | RIGHT | R01768, RHEA:24670, P47989 |
| S59 | set32_s_carotenoid r15 | RIGHT | R06946, Q9FGC7 ZEP |
| S60 | pb36_14 r31 | RIGHT | R07204, RHEA:15261, Q9UNU6 CYP8B1 |

## Changed steps (C number is the line in changes.txt)

| Line | Row and id | Label | Reason |
|---|---|---|---|
| C1 | dev24_107 r81 NEW | right | RHEA:10932, P00966 ASS1 |
| C2 | dev24_107 r33 NEW | wrong, known | Runs backwards |
| C3 | dev24_107 r80 NEW | right | RHEA:24020, P04424 ASL |
| C4 | dev24_124 r23 NEW | right | RHEA:24384, P38795 QNS1 |
| C5 | dev24_124 r20 NEW | right | RHEA:21360, Q06178, P53204, P25576 |
| C6 | fresh24_201 r2 NEW | right | RHEA:25294, R00710, P05091 ALDH2 |
| C7 | fresh24_202 r14 NEW | right | RHEA:22336, Q93088 BHMT. Fuller form of C10 |
| C8 | fresh24_202 r13 NEW | right, copy | RHEA:17433, Q8NE62. r1 is the same step and still solid |
| C9 | fresh24_202 r12 NEW | right | RHEA:52856, Q9UI17 DMGDH |
| C10 | fresh24_202 r7 GONE | good riddance | Replaced by r14 |
| C11 | fresh24_202 r1 GONE | name only | r1 stands |
| C12 | fresh24_204 r20 GONE | good riddance | r34 has the full reaction. Its enzyme id A0ACP2AN49 finds no human UniProt entry |
| C13, C14 | fresh24_207 r19, r17 NEW | name only | R-HSA-1482976. The two are copies of each other, in both trees |
| C15, C16 | fresh24_207 r17, r19 GONE | name only | Same ids stand |
| C17 | fresh24_218 r4 NEW | right | RHEA:22936, P0AF18 nagA |
| C18 | fresh24_218 r1 NEW | right | RHEA:25257 turned, P0A761 nanE runs this way |
| C19 | fresh24_218 r2 NEW | right | RHEA:23296, P0A6L4 nanA |
| C20 | fresh24_218 r5 NEW | right | RHEA:25253, P45425 nanK |
| C21 | fresh24_219 r2 NEW | right | RHEA:17233, R03163, P69922 fucI |
| C22 | fresh24_219 r3 GONE | good riddance | Now inside r2 |
| C23, C24 | fresh24_221 r16, r28 GONE | good riddance | Glycolysis, not xylitol degradation. Now possible |
| C25 | fresh24_221 r27 GONE | good riddance | R00835, oxidative pentose phosphate branch. Now possible |
| C26 | fresh24_221 r23 GONE | good riddance | 3-phosphoglycerate to ATP is not a reaction |
| C27, C28 | fresh24_221 r7, r5 GONE | good riddance | Ethanol fermentation. Now possible |
| C29 | pb36_1 r67 NEW | right | RHEA:11816, P06744 GPI |
| C30 | pb36_1 r66 NEW | right | RHEA:14729, P04075 ALDOA |
| C31 | pb36_1 r65 NEW | right | RHEA:16109, Q01813 PFKP |
| C32 | pb36_1 r57 GONE | name only | r57 stands |
| C33, C34 | pb36_12 r4 NEW, GONE | name only, now worse | Real (Q9GZT4, RHEA:13977). D-serine lost its KEGG and ChEBI ids |
| C35 | pb36_13 r30 GONE | name only | r30 stands |
| C36, C37 | pb36_2 r48, r49 GONE | name only | Both stand |
| C38 | pb36_32 r37 NEW | right | RHEA:22060, P12996 bioB |
| C39 | pb36_34 r7 NEW | right | RHEA:33435, P32352 ERG2 |
| C40 | pb36_34 r6 NEW | right | RHEA:21128, P25087 ERG6 |
| C41 | pb36_34 r9 NEW | right | RHEA:18501 turned, P25340 ERG4 runs this way |
| C42 | pb36_34 r5 NEW | right | RHEA:46560, P32353 ERG3 |
| C43 | pb36_34 r8 NEW | right | RHEA:33467, P54781 ERG5 |
| C44 | pb36_4 r73 NEW | unclear direction, copy | Its own UniProt line (P37837, step 2/3) makes GAP and F6P; the step uses F6P. KEGG M00007 is titled the way it is drawn. Copy of r21 |
| C45 | pb36_5 r57 NEW | right | R01127, RHEA:18445 |
| C46 | pb36_5 r57 GONE | good riddance | Backwards copy |
| C47 | pb36_6 r41 GONE | good riddance | Backwards copy. r41 now runs forward |
| C48 | pb36_9 r10 NEW | wrong, known | Runs backwards |
| C49 | pb36_9 r50 NEW | right, copy | RHEA:12276, P26440 IVD. r22 is the same step with FAD |
| C50 | pb36_9 r10 GONE | right step lost, known | The right direction, lost when C48 turned it |
| C51 | set32_s_aba r18 GONE | name only | r18 stands. r19 is a copy |
| C52, C54 | set32_s_carnitine r7 NEW, GONE | name only | Wrong in both trees: an enzyme-bound FeIV=O stage |
| C53 | set32_s_carnitine r2 GONE | name only | r2 stands |
| C55 | set32_s_cysteine r76 NEW | right | RHEA:14005, P32929 CTH |
| C56, C57, C58 | set32_s_glutathione r14, r15, r12 GONE | good riddance | Methionine cycle. AHCY, MTR, BHMT and MAT are on hsa00270, not hsa00480 |
| C59 | set32_s_glutathione r16 GONE | judgement call | CBS is on hsa00270 only. But so is CTH, and its step r17 stays solid with no source for cystathionine |
| C60 | set32_s_heme r36 NEW | wrong: organism | R12184. No reviewed human entry for EC 2.5.1.17 |
| C61 | set32_s_heme r30 NEW | wrong: organism | R05220. The human gene KEGG links, MMAB Q96EY8, works on cobalamin (RHEA:56796) |
| C62 | set32_s_heme r36 GONE | good riddance | Earlier wrong form of C60 |
| C63, C64 | set32_s_ketone r21, r19 NEW | name only | Same ids stood before |
| C65 to C68 | set32_s_ketone r19, r21, r20, r23 GONE | name only | All stand |

## Faults by cause

Steps are counted once, under the main cause. Paths are under `slim/t2pw_slim`.

| # | Cause | Steps | Where |
|---|---|---|---|
| 1 | **A database step is solid because the organism has a gene for the EC number.** The gene does something close but different. | 4: S35, S38, C60, C61 | `lookup/kegg.py:316`, the rule that takes every reaction on the pathway's own map |
| 2 | **Another pathway's step comes in as this pathway's.** The model marked r11 a neighbour. The KEGG split then wrote its two sub-steps as "core", so the scope check let them pass. A summary step is never dashed. | 3: S2, S22, S24 | `lookup/kegg_split.py:268` (`scope="core"`), `build/scope.py:91` and `:158` |
| 3 | **An inner stage of one enzyme is kept as a step.** | 2: S5, S11. Also C52 | `build/scope.py:97` accepts any core paper step. I found no check for this |
| 4 | **A paper about engineered yeast gives plant products to yeast.** | 2: S4, S17 | Same line, `build/scope.py:97`. The organism check raised no note |
| 5 | **A passage about "bacteria" is given to human.** The organism check reads Latin species names. This passage names none, so it answers "none" and the step stays. | 2: S9, S10 | `lookup/quote_judge.py:25`, `:26` and `:108` (`return "none"`) |
| 6 | **A generic Reactome compound is joined to a specific one through its synonyms.** | 2: S39, S41 | `lookup/reactome.py:93` looks like the cause. I did not run it to prove it |
| 7 | **Many steps drawn as one, with an enzyme that does one part.** | 2: S14, S27 | No check found |
| 8 | **The same compound in and out.** `rhea.py:213` sees it but nothing drops the step. | 1: S31. Four more rows have one: dev24_103 r1, fresh24_217 r9, fresh24_223 r19, set32_s_galactose r3 | No general check. `lookup/reactome.py:113` has one for its own steps |
| 9 | **A short symbol takes a wrong ChEBI id.** "Pi" became phenyl isocyanate. | 1: S34. fresh24_223 has the same wrong id, unused | `lookup/compounds.py:164`. Five ChEBI entries match "Pi" and the no-stereo rule picks this one |
| 10 | **A shared compound is enough to belong.** | 1: S50 | `build/scope.py:98`, "it has glycine, the pathway's subject" |
| 11 | Known: turned the wrong way | 2: C2, C48 | Being fixed |

Steps that are right but damaged:

- **Copies.** C8, C44 and C49 copy a solid step because the new UniProt route writes another form of a compound or acceptor.
  Over all open rows, 9 pairs of solid steps cite the same KEGG reaction (pb36_2, 4, 14, 15, 32). Some differ only in a cofactor name.
- **One of the pb36_14 pair is wrong.** r52 cites R03719 but makes trihydroxycholestanoyl-CoA. r14 has the right product, choloyl-CoA.
- **Lost molecules.** S53 has no H2O2, because `lookup/rhea.py:234` adds nothing when the match is "not sure enough".
- **Lost ids.** C33: D-serine lost its ids when its name became "D-Ser".
- **Ammonia and glutamine together** also in dev24_121 r50.

## What this says

- Tonight's UniProt pathway-line steps are good. All the wrong NEW steps came from KEGG or a turned direction, not from that route.
- Paper-only steps are the weak part: 11 of 15 are wrong. Causes 3, 4, 5, 8, 9 and 10 cost only paper steps.
- Scope checks removed 11 steps (C12, C23 to C28, C56 to C59). None was a clear loss. C59 is the one to decide.

## For the product owner

1. Does a net step count as right when its enzyme does only one part (S14, S27)?
2. Does making a building block for another pathway count as this pathway (S50, C59)? r16 and r17 should share one answer.
