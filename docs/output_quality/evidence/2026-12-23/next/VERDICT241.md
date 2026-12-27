# Review of job 241: four closed papers read in full

**APPROVE WITH CONDITIONS.** The measurement is sound; every number was reproduced. By the fixed marks the result is **not decided**, with r26 and without it.
Conditions are on the wording only: the closing line must say (1) not decided, (2) the change between two draws of the same side is at least as large as every FULL change,
(3) two of the four rows had no room to get better. Nothing is to be merged.

## 1. The marks (FULL against ABSTRACT, gap first, then pieces, then lost steps)

| row | gap | pieces | solid | right step lost for good | call |
|---|---|---|---|---|---|
| r12 Allantoin, anaerobic | 2 to 1 | 5 to 4 | 6 to 11 | none | **better** |
| r10 Anhydro-MurNAc | 4 to 4 | 1 to 1 | 2 to 2 | none | same |
| r11 Phylloquinol | 0 to 3 | 1 to 1 | 15 to 12 | yes, geranylgeranyl to phytyl diphosphate | **worse** |
| r26 Fatty acid biosynthesis | 1 to 1 | 1 to 1 | 42 to 42 | none (the 42 are identical) | same |

- With r26: better 1, worse 1, same 2 of 4. Mark 1 needs 2 better and none worse: not met. Mark 2 needs 0 better: not met. So **not decided**.
- Without r26: better 1, worse 1, same 1 of 3. The same call.
- It does not hang on which ABSTRACT draw is used. Against job 239's ABSTRACT: r12 better (5 to 1), r10, r11 and r26 same: 1 better, 0 worse. Also not decided.

## 2. Was the comparison fair? Yes, all four rows (a.py, rd.py, m.py)
- Commit b4a431fd: one line of run.py changed (+1 -1), no other file, run.py still 400 lines. frz-241f is clean on it. No PMID and no path in the code. tests/unit rerun: 696 passed, 0 survivors.
- PDF read: text_source `pdf_user` on all four, 29094, 33486, 47801 and 37115 characters, one text chunk each; nothing was cut by RAG. The PDFs beside the runs have the same checksums as job 239's. None is in git.
  r10 lost 3019 characters of page 3 to the page cap; the gap words found in the raw PDF are all in the text the run read.
- Same queries, same candidates, same database frame on all sides of every row. `kept` is the only frame field that differs, and it holds only the given PMID.
- One new reply cache for the three sides. Extraction and loop calls of FULL differ from ABSTRACT by prompt only. r26 FULL made 1 live call and reused 40 replies, so its search loop is the same as ABSTRACT's.
- Databases: hmdb refused everywhere. No KEGG, Rhea or UniProt refusal in any of the 12 runs. OpenAlex rate limited on r12 and r26; it cannot matter, the PMIDs are swapped in.
- BASE is not "no paper" on r12: its loop read PMID 41016821 and took one solid step from it.
- Cost 0.0709, 12 of 12 wrapper reports with 0 survivors.

## 3. Steps lost first
| row | step in ABSTRACT | label | record read | lost for good? |
|---|---|---|---|---|
| r11 r15 | geranylgeranyl-PP to phytyl-PP | right | KEGG R02063, CHLP Q9CA67 (EC 1.3.1.83) | yes in this run: no other solid step of FULL makes phytyl-PP, and geranylgeranyl-PP is not in the file |
| r11 r17, r18, r19 | the same conversion in three reductions | repeat of r15 (KEGG itself says R02063 = R08754 + R08755 + R08756) | R08754, R08755, R08756 | goes with r15 |
| r12 r12 | ureidoglycolate to oxalurate (allD) | not lost, FULL r16 | RHEA:15329, P77555 | no |
| r10 r4 | MurNAc-6P to GlcNAc-6P + lactate | not lost, FULL r13 | RHEA:26410, P76535 | no |
| r11 r6, r7, r13 | names only | not lost, FULL r11, r12, r17 | RHEA:10196, 17009, 40551 | no |

Lost: 4 = right 1, repeat 3. It is one enzyme and one conversion. Across the five runs of r11 this step is there in 2 (BASE, ABSTRACT) and absent in 3 (FULL, both of job 239).
It is there exactly when the search loop asked KEGG for phytyl diphosphate. The FULL loop asked for phylloquinone instead. So the paper did not remove it; the loop did not look.

## 4. Steps gained
| row | step in FULL | label | record read | source |
|---|---|---|---|---|
| r12 r9 | oxalurate + phosphate to oxamate + carbamoyl phosphate | right | RHEA:22984, allF Q47208 | the given paper and Rhea |
| r12 r18 | allantoate to (S)-ureidoglycine | right, fills gap step 1 | RHEA:27485, allC P77425 | database (GO list) |
| r12 r22 | ureidoglycine to (S)-ureidoglycolate | right, fills gap step 2 | KEGG R05554, allE P75713 | database |
| r12 r17 | ATP + NH3 + HCO3- to carbamoyl phosphate | right, but the arrow is backwards for this pathway, which ends by making ATP | RHEA:10152, KEGG R00150, allK P37306 | database |
| r12 r20 | (S)-ureidoglycolate to glyoxylate + urea | right, side branch to glyoxylate | RHEA:11304, allA P77731 | database |
| r11 r20 | phylloquinone + NADH to phylloquinol | right by record, weak: UniProt names no phylloquinone for the enzyme (Q9LSQ5). The same step is dashed in ABSTRACT (r16) | KEGG R03816, map 00130 | database |

Gained: 6 = right 6, other pathway 0, repeat 0, wrong or unclear 0 (r17 and r20 of the two rows with the remarks above).
Net real steps: +6 and -1. Five more pairs are the same step under another name.

## 5. Is each largest gap real?
| row | what the ruler says | what is true | does the change vanish under a correct match? |
|---|---|---|---|
| r12 | ABSTRACT steps 1 and 2, FULL step 6 | ABSTRACT: real, and steps 5 and 6 are missing too. FULL: not real. Step 6 is solid as r17. The ruler misses it because the record has HCO3- where the list has CO2. Direction is not the cause: with CO2 put in, the gap is 0 whichever way it is written | no, it grows: 2 to 0. Its pieces are 3, not 4 ("ureidoglycine" and "(S)-2-ureidoglycine" are one compound, both C02091) |
| r11 | FULL steps 0, 1, 2 | real, but it is one enzyme and one KEGG lump, so 3 overstates it | no, it stays worse |
| r10 | GlcNAc-6P to UDP-GlcNAc, all sides | real | no change to vanish |
| r26 | C4 dehydration, all sides | not real: solid in every run on the carrier protein (r6 or r7) | gap 0 on all sides, still same |

With a correct match the calls stay: r12 better, r11 worse, r10 and r26 same. Not decided.

## 6. How far one run a side carries
- Two draws of the same ABSTRACT side, same tree, same paper: gap 5 to 2 on r12 and 3 to 0 on r11. BASE did the same thing on the same two rows. FULL moved 1 and 3.
  On the two rows that moved, a redraw alone moves as much. One run a side cannot tell paper from chance here.
- r12: the gap went only because three steps came together: r9 (paper), r18 and r22 (database). Take any one out and the gap is 2 again (d.py).
  r18 came from the loop asking GO:0000256; BASE asked the same list without this paper. r9 has a twin from the same list (r19), dashed only because r9 was already there. So the paper's share cannot be shown.
- **Room.** r26 (naming artefact, one piece) and r11 (gap 0, one piece in ABSTRACT) could not get better at all. The r11 paper never mentions geranylgeranyl. The r10 paper names the enzyme of the first of its four gap steps and nothing of UDP-GlcNAc.
  Only r12 could really improve. "At least 2 of 4" was close to out of reach before the runs, as in job 239.
- What can be said: on the one row where the full text speaks of the gap, the gap closed, in one draw. That is a lead, not a result.

## 7. The given papers' steps that ended dashed
Count confirmed: FULL took 32 (r12 10, r10 12, r11 9, r26 1), solid 4, dashed 28. ABSTRACT 11, 2 and 9. Rule: no database record and no Rhea match, 27 of 28. The other (r10 t2) has no rule note.
The rule was applied as written. As a statement of fact it is wrong on many: a record exists, the step as written did not match it. I read all 28 against their quotes, not a sample:

| label | count | steps |
|---|---|---|
| repeat of a step the same file has solid | 13 | r12 r2 r3 r4 r5 r10; r10 r1 r2; r11 r5, and the lumps r11 r1 r2 r3 r6 and r26 r1 |
| right and new | 5 | r10 r3 (AmpD P13016), r9 (NagZ P75949, known step 0), t1 (AmpG P0AE16); r11 t1 t2 (plastid and peroxisome, fits MENB Q8GYN9; paper only) |
| real, another branch or pathway | 9 | r12 r7 r8 (glycolate route, P77161, P77364); r10 r4 r5 r6 r7 r8 (peptide side, P37773 P0ACV6 P51981 P15288 P76008), r10 (NagK P75959); r11 r7 (plastoquinone) |
| not a step | 1 | r10 t2 (outflow seen in a mutant) |

So 27 of 28 are real chemistry, 1 is not. r12 r3 names an enzyme the record no longer supports (allE does it); r11 r5 ends in phylloquinone where the record ends in phylloquinol.
Setting all 28 to solid moves no FULL gap (sim.py): r12 1, r10 4, r11 3, r26 1. The dashing rule did not hold any gap open. It does hide 5 right new steps, 3 of them on r10.

## 8. Where the report and I differ
1. r12's last gap: the report blames direction. The cause is HCO3- against CO2.
2. Left out: r26 and r11 had no room; r11's loss follows from what the loop asked, not from the paper; BASE asked the same GO list on r12.
3. Left out: 13 of the 28 dashed steps repeat solid ones, so "27 of 28 have no record" must not be read as "the databases do not know them".
4. Left out: on r10 FULL 7 of the 19 dashed steps (r15 to r21) are second copies the loop proposed; 6 were refused because no loop tool can show the text of the user's PDF. Note only.
Everything else matches: gaps, pieces, counts, cost, fairness.

## Not proven
- That the paper caused r12's gain, or that a full text caused r11's loss.

## Not checked
- No live rerun. RHEA, UniProt: about 30 small lookups. KEGG: cached answers only, no request sent. No model call. No filter stop.
- Solid steps that are on both sides were not labelled. Why records do not match the paper's wording was not looked into (out of the brief).

## For the product owner
Whether the lead on r12 is worth a test that can answer: only rows whose paper names the gap steps, and three draws a side. The brief ties job 240 to mark 1, and mark 1 was not met.

Scripts: C:/t/slimfetch/j241rev (run.sh; a, show, ag, rd, sim, m, d, q, txt, kegg .py). All through bounded_run.py, 0 survivors.
Lines on the branch: t2pw_slim +1 -1, tests 0. Never merge.
