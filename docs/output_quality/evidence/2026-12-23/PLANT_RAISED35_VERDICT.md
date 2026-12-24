# Job 148 on 100 plant rows: the 35 raised steps. KEEP, no change

Rule read at 3b8e7248. In memory it raises the same 35 (plant) and the same 43 (open rows). Ids: KEGG reaction, Arabidopsis UniProt record, Rhea.

| Mark | Core | Neighbour | Loose | Total |
|---|---|---|---|---|
| Right | 6 | 21 | 4 | 31 |
| Unclear | 0 | 2 | 0 | 2 |
| Wrong | 0 | 0 | 2 | 2 |
| Total | 6 | 23 | 6 | 35 |

**Right and not loose: 27 of 35 (77%).** Right on chemistry alone: 31 of 35 (89%).
Two marks are close calls: g_3 r27 and r33. With both as loose it is 25 of 35 (71%). I first marked r33 loose, then moved it: it also uses
glucose 6-phosphate, which r74 makes, so UDP-glucose is not its only link. I made that change after the first run of the tests below.
11 of the 35 are in one row, sucrose (g_3): 6 of 11 good. The other eight rows: 21 of 24 good (88%).

## The steps
| Row | Step | Ids | 1. Chemistry | 2. Place | Why |
|---|---|---|---|---|---|
| g_2 ascorbate | r32 | R03186 | right | neighbour | No enzyme needed. In AraCyc's ascorbate glutathione cycle. KEGG hangs peroxidase on it |
| g_2 | r35 | R09540, Q05431 | right | neighbour | Ascorbate peroxidase, same cycle; r32 and r14 bring ascorbate back |
| g_2 | r34 | R07679, Q9SU56, RHEA:32367 | right | neighbour | Second half of the last enzyme's full reaction; r14 uses the product |
| g_3 sucrose | r25 | R00805, Q93XN8, RHEA:19289 | right | core | Last step. Solid r70 is the same step under a wrong compound id |
| g_3 | r39 | R05196, Q8RXD9 | right | core | AraCyc lists this enzyme step in sucrose biosynthesis II |
| g_3 | r14 | R00028, gene AT5G11720 | right | neighbour | Maltose from starch to glucose, the same change as r39. No reviewed UniProt record found |
| g_3 | r24 | R00801, Q9LQF2 | right | neighbour | Invertase; r26 and r74 use both products |
| g_3 | r27 | R00948, P55230, RHEA:12120 | right | neighbour | Starch branch from glucose 1-phosphate. Close call: it runs in the plastid |
| g_3 | r33 | R02737, Q9SYM4, RHEA:18889 | right | neighbour | Trehalose 6-phosphate from two route compounds. Close call |
| g_3 | r13 | R00010, Q9SU50, RHEA:32675 | right | loose | Trehalose breakdown, joined by glucose only |
| g_3 | r19 | R00306, EC 3.2.1.21 (Q9FZE0) | right | loose | Cell wall sugar breakdown, joined by glucose only |
| g_3 | r35 | R02887, R11308, Q9SRX3 | right | loose | Same |
| g_3 | r37 | R03527, Q9FZE0 | right | loose | Any beta-glucoside, joined by glucose only |
| g_3 | r38 | R03921 | wrong | loose | C16688 is the bacterial sucrose phosphate (made by R00811, no plant gene). The plant makes C02591 (R00766) |
| g_6 proline | r19 | R00667, Q9FNK4, RHEA:13877 | right | core | AraCyc proline biosynthesis III. Solid r62 and r65 are its general form |
| g_6 | r23 | R01252, Q24JN5, RHEA:18945 | wrong | loose | The plant enzyme works on proline inside a protein. The free proline enzyme (EC 1.14.11.57) has no plant gene |
| g_9 serine | r32 | R00945, Q9SZJ5, RHEA:15481 | right | core | Copy of solid r6 with the second product added |
| g_9 | r28 | R00585, Q56YA5, RHEA:22852 | right | neighbour | Uses serine; r15 uses the product |
| g_9 | r29 | R00589, Q2PGG3, RHEA:10980 | right | neighbour | Uses serine |
| g_9 | r41 | R02722, P25269, RHEA:10532 | right | neighbour | Tryptophan synthase, uses serine |
| g_9 | r35 | R01518, O04499, RHEA:15901 | unclear | neighbour | KEGG draws it this way; UniProt lists it under glycolysis, which runs the other way |
| g_10 threonine | r17 | R01466, Q9S7B5, RHEA:10840 | right | core | Last step of the pathway, missing until this job |
| g_20 tryptophan | r24 | R00685, Q8RY79 | unclear | neighbour | UniProt gives this gene other products (RHEA:55532, 55524). AraCyc does list tryptamine |
| g_36 pantothenate | r8 | R00904, Q9STS1, RHEA:30695 | right | neighbour | Makes beta-alanine. KEGG's gene list names other enzymes |
| g_36 | r9 | R00905, Q8H183, RHEA:11184 | right | neighbour | Makes beta-alanine |
| g_36 | r13 | R03018, O80765, RHEA:16373 | right | neighbour | First step to coenzyme A |
| g_36 | r20 | R04441, Q9LIR4, RHEA:24809 | right | neighbour | Makes what r4 uses |
| g_43 glutathione | r25 | R00644, Q05431, RHEA:22996 | right | neighbour | r6 uses the product |
| g_43 | r28 | R01262, Q8VYW6, RHEA:23904 | right | neighbour | Gamma-glutamyl cycle. Copy of solid r79 |
| g_43 | r32 | R02743, Q8GY54, RHEA:20505 | right | neighbour | AraCyc gamma-glutamyl cycle (plant) |
| g_43 | r34 | R03749, Q84MC1, RHEA:20505 | right | neighbour | Same cycle; r16 uses 5-oxoproline |
| g_43 | r33 | R03522, P42760, RHEA:16437 | right | neighbour | Glutathione transferase, general form |
| g_43 | r40 | R12578, O04005 | right | neighbour | AraCyc has it for this peroxiredoxin. UniProt names thioredoxin instead (RHEA:62620) |
| g_85 nicotinamide | r19 | R01273, EC 3.2.2.3 | right | core | AraCyc NAD salvage (plants). UniProt Q9SJM7 does not list this substrate |
| g_85 | r28 | R10633, Q9FE17, RHEA:43636 | right | neighbour | Real source of nicotinamide |

Copies: g_9 r32 and g_43 r28 repeat a solid step. g_3 r25 and g_6 r19 repeat one in part. They are right but add little.

## What the loose ones share
Four of six (g_3 r13, r19, r35, r37) break a sugar down to glucose and join only because step r74 uses glucose. Glucose joins 6 of the 78 raised
steps, all in this one row. The other two (g_3 r38, g_6 r23) are chemistry faults, and no join test catches both.

## Tests tried in memory (no code changed)
| Test added to the rule | Plant raised | Good | Loose | Open raised | Known steps |
|---|---|---|---|---|---|
| none (as built) | 35 | 27 | 6 | 43 | +25 |
| join compound is the subject, or in at most 100 KEGG reactions (70 gives the same) | 29 | 25 | 2 | 43 | +25 |
| same, at most 30 | 29 | 25 | 2 | 40 | +24 |
| join compound is the subject, or on at most 20 KEGG maps | 28 | 25 | 2 | 43 | +25 |
| same, at most 12 | 27 | 24 | 2 | 34 | +22 |
| the raised step or its partner has the subject | 24 | 21 | 2 | 33 | +21 |
| every compound has a structure or is a side compound | 25 | 19 | 4 | 40 | +25 |

- Best: the 100-reaction test. It drops the four glucose steps, loses no known step and lifts the share to 25 of 29 (86%).
- It also drops two good steps, r14 and r39, and r39 is core. So no test here drops the loose ones without a loss.
- It acts in one row of the 16 with raises. It was picked after reading that row, so it is not proved as a general rule.
- Also tried: drop a step whose substrate is in no other reaction the plant can run. It drops one wrong, one loose, two unclear and one good step. Not worth it.

## Verdict: keep job 148
The rule brings in real, connected steps: 27 of 35, with six core steps among them, one the missing last step of threonine. Do not take it back.
I would not tighten on one row. Test the 100-reaction limit if glucose or a compound like it does this again in rows nobody has read.

**For the product owner:** is it worth losing two good sucrose steps to remove four random ones? If yes, use the 100-reaction limit.

**Older fault to log (not job 148):** g_3 solid steps r70, r71 and r76 carry C16688 for sucrose phosphate. The plant's compound is C02591.
It doubles the last step (r25 and r70) and makes the wrong r38 look fed. r38 itself came from the KEGG map.

Not checked: papers. Marks rest on KEGG, UniProt and AraCyc records. One reader. No hold row, no model call, no refusal, 0 surviving processes.
Scripts and output: `C:/t/slimfetch/plant/rev/` (`tests.py`, `tests2.txt`, `marks.txt`, first marks in `marks_first.txt`).
