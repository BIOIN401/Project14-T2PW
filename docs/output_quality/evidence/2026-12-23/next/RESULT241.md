# Job 241: the four closed papers read in full. Tables, unlabelled

## Summary (by the ruler: gap, then pieces; no step labelled, marks not called)
- FULL against ABSTRACT, four rows: better 1 (r12), worse 1 (r11), same 2 (r10, r26). Largest gap smaller in 1 (r12, 2 to 1), larger in 1 (r11, 0 to 3).
- Without r26 (spaces lost in its PDF text, noted before any run): better 1, worse 1, same 1 of 3. Gap smaller in 1 of 3, larger in 1 of 3.
- Chance, same tree and same abstract drawn twice (ABSTRACT of job 239 against ABSTRACT now): r12 gap 5 to 2, r11 gap 3 to 0, r10 and r26 unchanged.
- So no FULL gap change is larger than chance. r12 gains 1 where chance moved 3. r11 loses 3, and chance moved 3 on the same row.

## Fairness, checked on the 12 runs
- All finished, 0 surviving processes in all 12 live wrapper reports. ABSTRACT `abstract_only`, FULL `pdf_user` on all four given papers.
- Per row the three sides have the same search queries, the same candidate set (r12 0, r10 0, r11 2, r26 194) and the same database frame (r11 KEGG 11, r26 KEGG 59, r12 and r10 none). The search kept no paper in any run.
- Databases: hmdb refused every run, this job and job 239. No other was unreached. ols4 was asked only by r10 ABSTRACT and FULL and by r11 FULL, and answered.
- OpenAlex (a paper source): not reached on all sides of r12 and r26, job 239's side too. Reached on all sides of r10 and r11.
- KEGG: no refusal in the notes (check.py flags r26 BASE, but that note is the OpenAlex rate limit and only names KEGG).
- One new reply cache for the three sides. Identical prompts give identical replies (r26 FULL: 1 live call, 40 cached).

## Rows
Gap, pieces, longest run = job 196 ruler over solid steps. Known = steps of the reference list found. "239" = job 239's ABSTRACT run.

| row | side | gap | pieces | run | solid | dashed | known | papers | cost |
|---|---|---|---|---|---|---|---|---|---|
| r12 allantoin | BASE | 2 | 4 | 2 | 5 | 7 | 4/7 | 1 (search loop, PMID 41016821) | 0.0059 |
| | ABSTRACT | 2 | 5 | 1 | 6 | 9 | 3/7 | 1 abstract | 0.0071 |
| | FULL | 1 | 4 | 5 | 11 | 10 | 4/7 | 1 PDF | 0.0079 |
| | 239 | 5 | 4 | 1 | 5 | 13 | 1/7 | 1 abstract | (0.0040) |
| r10 anhMurNAc | BASE | 4 | 1 | 2 | 2 | 0 | 2/8 | 0 | 0.0014 |
| | ABSTRACT | 4 | 1 | 2 | 2 | 6 | 2/8 | 1 abstract | 0.0067 |
| | FULL | 4 | 1 | 2 | 2 | 19 | 2/8 | PDF + PMID 36256497 | 0.0089 |
| | 239 | 4 | 1 | 2 | 2 | 4 | 2/8 | 1 abstract | (0.0046) |
| r11 phylloquinol | BASE | 0 | 1 | 11 | 15 | 0 | 7/7 | 0 | 0.0039 |
| | ABSTRACT | 0 | 1 | 11 | 15 | 3 | 7/7 | 1 abstract | 0.0032 |
| | FULL | 3 | 1 | 11 | 12 | 8 | 4/7 | 1 PDF | 0.0095 |
| | 239 | 3 | 1 | 11 | 12 | 1 | 4/7 | 1 abstract | (0.0028) |
| r26 fatty acid | BASE | 1 | 1 | 8 | 42 | 19 | 27/31 | 0 | 0.0107 |
| | ABSTRACT | 1 | 1 | 8 | 42 | 18 | 27/31 | 1 abstract | 0.0044 |
| | FULL | 1 | 1 | 8 | 42 | 18 | 27/31 | 1 PDF | 0.0015 |
| | 239 | 1 | 1 | 8 | 42 | 18 | 27/31 | 1 abstract | (0.0062) |
| all four | BASE / ABSTRACT / FULL / 239 | | | | 64 / 65 / 67 / 61 | 26 / 36 / 55 / 36 | 40 / 39 / 37 / 34 of 53 | | 0.0709 for job 241 |

Gap steps left:
- r12 BASE and ABSTRACT: allantoate to S-ureidoglycine to (S)-ureidoglycolate. FULL: carbamoyl phosphate + ADP to ammonium + ATP + CO2. FULL holds a solid KEGG R00150 step written the other way round (r17), and the ruler does not count it.
- r10, all sides: the four steps from GlcNAc-6-P to UDP-GlcNAc.
- r11 FULL and 239: the three geranylgeranyl to phytyl diphosphate reductions.
- r26, all sides: 3-hydroxybutyric acid to but-2-enoic acid.

Extra papers (found by the search loop, not given):
- r10 FULL, PMID 36256497: one step cites it, r8 tetrapeptide to tripeptide, dashed, also citing the given paper. No solid step comes from it. ABSTRACT did not keep this paper.
- r12 BASE, PMID 41016821: one step, r11 N-carbamoyl-2-oxoglycine + phosphate to carbamoyl phosphate + oxamate, solid, also Rhea.

## Steps taken from the given paper

| row | side | taken | solid | dashed |
|---|---|---|---|---|
| r12 | ABSTRACT / FULL / 239 | 5 / 10 / 4 | 2 / 3 / 1 | 3 / 7 / 3 |
| r10 | ABSTRACT / FULL / 239 | 3 / 12 / 3 | 0 / 0 / 0 | 3 / 12 / 3 |
| r11 | ABSTRACT / FULL / 239 | 2 / 9 / 1 | 0 / 1 / 0 | 2 / 8 / 1 |
| r26 | ABSTRACT / FULL / 239 | 1 / 1 / 1 | 0 / 0 / 0 | 1 / 1 / 1 |
| all | ABSTRACT / FULL / 239 | 11 / 32 / 9 | 2 / 4 / 1 | 9 / 28 / 8 |

Dashed by rule: "no database record and no Rhea match" for ABSTRACT 9 of 9, FULL 27 of 28, 239 8 of 8. The other FULL one is a transport (r10 t2) with no rule note.

Solid steps citing the given paper, FULL: r12 r1 allantoin to allantoate (RHEA:30819), r6 glyoxylate to tartronic semialdehyde (KEGG R00013), r9 oxaluric acid + phosphate to carbamoyl phosphate + oxamate (RHEA:22984); r11 r4 demethylphylloquinone reduction (KEGG R11061).

## Text of the PDFs (counts only)

| row | pages | chars / words | cut before extraction |
|---|---|---|---|
| r12 | 6 | 29094 / 4357 | none by size |
| r10 | 7 | 33486 / 5265 | 3019 chars of page 3 (cap of 8000 per page) |
| r11 | 12 | 47801 / 6650 | none by size |
| r26 | 6 | 37115 / 2212 | none by size, but 68% of characters are in "words" over 30 letters (pypdf; pdfplumber is not installed) |

No control-character warnings. Reference sections are dropped by `read_pdf`. RAG cut no paper (all under 12000 words).

## How it was run
- BASE C:/t/frz-239a, ABSTRACT C:/t/frz-239g, FULL C:/t/frz-241f (b4a431fd: 3d6d216a plus one changed line in run.py; test only, not for merge). Outputs C:/t/fast/j241/{base,abstract,full}.
- Scripts in C:/t/slimfetch/j241: prep.py, proof.py, pdfstat.py, row.sh and par2.sh (copies with the new cache), triple.sh, cost.py, check.py, mkreport.py + report_main.py (make report.py), extra.py, repeats.py, solid.py. Outputs: table.txt, steps.txt, given.txt, papers.txt.
- tests/unit on b4a431fd: 696 passed, 0 survivors. Cost 0.0709 of the 0.15 cap over 12 runs.
- One fix to the copied report before the final tables: job 239's run() let a dashed copy of a solid step take over its line. It changed which copy r12 RHEA:22984 shows (now the paper's r9, not a dashed database r19). Counts did not change. Fed job 239's output, the step lines for these rows still match its steps.txt.

## Not checked
- No step is labelled right, wrong or a repeat. A step is matched across sides by its names without direction, so the same reaction under other names shows as one gain and one loss (marked "same record").
- Each side ran once in this job. Chance rests on one pair of draws a row.
- Whether pdfplumber, or a better r26 text, would change r26.

## Every solid step gained or lost
`abstract->full` is the comparison of the marks. `abstract239->abstract` is chance.

### abstract->full
- GAINED | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r9 | oxaluric acid + phosphate -> carbamoyl phosphate + oxamate | enzymes oxamate transcarbamoylase | EC none | records Rhea:RHEA:22984 | from paper PMID:10601204 | evidence db:Rhea, paper:PMID:10601204 | absent from the other run
- GAINED (same record solid on the other side) | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r16 | (S)-ureidoglycolate + NAD+ -> H+ + NADH + oxaluric acid | enzymes allD | EC ['1.1.1.350'] | records Rhea:RHEA:15329 | from database only | evidence db:Rhea | absent from the other run | same record on the other side: r12 [solid/] (S)-Ureidoglycolate + NAD+ -> H+ + N-carbamoyl-2-oxoglycine + NADH
- GAINED | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r17 | Ammonia + ATP + HCO3- -> ADP + carbamoyl phosphate + H+ + H2O | enzymes carbamate kinase, allK | EC ['2.7.2.2'] | records KEGG:R00150, Rhea:RHEA:10152 | from database only | evidence db:KEGG, db:Rhea | absent from the other run
- GAINED | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r18 | allantoate + H+ + H2O -> (S)-2-ureidoglycine + Ammonia + CO2 | enzymes allC | EC ['3.5.3.9'] | records Rhea:RHEA:27485 | from database only | evidence db:Rhea | absent from the other run
- GAINED | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r20 | (S)-ureidoglycolate -> glyoxylate + urea | enzymes allA | EC ['4.3.2.3'] | records Rhea:RHEA:11304 | from database only | evidence db:Rhea | absent from the other run
- GAINED | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r22 | H2O + ureidoglycine -> (S)-ureidoglycolate + Ammonia | enzymes (S)-ureidoglycine aminohydrolase | EC ['3.5.3.26'] | records KEGG:R05554 | from database only | evidence db:KEGG | absent from the other run
- LOST (same record solid on the other side) | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r12 | (S)-Ureidoglycolate + NAD+ -> H+ + N-carbamoyl-2-oxoglycine + NADH | enzymes allD, ureidoglycolate dehydrogenase [NAD(P)(+)] | EC ['1.1.1.350'] | records KEGG:R02935, Rhea:RHEA:15329 | from database only | evidence db:KEGG, db:Rhea | absent from the other run | same record on the other side: r16 [solid/] (S)-ureidoglycolate + NAD+ -> H+ + NADH + oxaluric acid
- GAINED (same record solid on the other side) | r10 1,6-Anhydro-N-acetylmuramic Acid Recycling (Escherichia coli) | r13 | H2O + N-acetyl-D-muramate 6-phosphate -> (R)-lactate + N-acetyl-D-glucosamine 6-phosphate | enzymes etherase, N-acetylmuramic acid 6-phosphate etherase | EC ['4.2.1.126'] | records Rhea:RHEA:26410 | from database only | evidence db:Rhea | absent from the other run | same record on the other side: r4 [solid/core] H2O + N-acetyl-D-muramate 6-phosphate -> D-lactic acid + N-acetyl-D-glucosamine 6-phosphate
- LOST (same record solid on the other side) | r10 1,6-Anhydro-N-acetylmuramic Acid Recycling (Escherichia coli) | r4 | H2O + N-acetyl-D-muramate 6-phosphate -> D-lactic acid + N-acetyl-D-glucosamine 6-phosphate | enzymes N-acetylmuramic acid 6-phosphate etherase | EC ['4.2.1.126'] | records Rhea:RHEA:26410 | from database only | evidence db:Rhea | absent from the other run | same record on the other side: r13 [solid/core] H2O + N-acetyl-D-muramate 6-phosphate -> (R)-lactate + N-acetyl-D-glucosamine 6-phosphate
- GAINED (same record solid on the other side) | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r11 | (1R,6R)-6-Hydroxy-2-succinylcyclohexa-2,4-diene-1-carboxylate -> H2O + o-succinylbenzoate | enzymes menD; 2-succinyl-5-enolpyruvyl-6-hydroxy-3-cyclohexene-1-carboxylate synthase | EC ['4.2.1.113'] | records KEGG:R04031, Rhea:RHEA:10196 | from database only | evidence db:KEGG, db:Rhea | absent from the other run | same record on the other side: r6 [solid/core] (1R,6R)-6-Hydroxy-2-succinylcyclohexa-2,4-diene-1-carboxylate -> 2-Succinylbenzoate + H2O
- GAINED (same record solid on the other side) | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r12 | ATP + CoA + o-succinylbenzoate -> 2-Succinylbenzoyl-CoA + AMP + Diphosphate | enzymes menE; o-succinylbenzoic acid---CoA ligase | EC ['6.2.1.26'] | records KEGG:R04030, Rhea:RHEA:17009 | from database only | evidence db:KEGG, db:Rhea | absent from the other run | same record on the other side: r7 [solid/core] 2-Succinylbenzoate + ATP + CoA -> 2-Succinylbenzoyl-CoA + AMP + Diphosphate
- GAINED (same record solid on the other side) | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r17 | demethylphylloquinol + S-adenosyl-Lmethionine -> H+ + Phylloquinol + S-Adenosyl-L-homocysteine | enzymes MENG, menG; demethylphylloquinol methyltransferase, demethylphylloquinol methyltransferase | EC ['2.1.1.329'] | records KEGG:R04994, PlantCyc:2.1.1.329, Rhea:RHEA:40551 | from database only | evidence db:KEGG, db:PlantCyc, db:Rhea | absent from the other run | same record on the other side: r13 [solid/core] Demethylphylloquinol + S-adenosyl-l-methionine -> H+ + Phylloquinol + S-Adenosyl-L-homocysteine
- GAINED | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r20 | H+ + NADH + phylloquinone -> NAD+ + Phylloquinol | enzymes NAD(P)H dehydrogenase (quinone) | EC ['1.6.5.2'] | records KEGG:R03816 | from database only | evidence db:KEGG | absent from the other run | same record on the other side: r16 [possible/core] H+ + NADH + vitamin K1 -> NAD+ + Phylloquinol
- LOST (same record solid on the other side) | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r6 | (1R,6R)-6-Hydroxy-2-succinylcyclohexa-2,4-diene-1-carboxylate -> 2-Succinylbenzoate + H2O | enzymes menD; 2-succinyl-5-enolpyruvyl-6-hydroxy-3-cyclohexene-1-carboxylate synthase | EC ['4.2.1.113'] | records KEGG:R04031, Rhea:RHEA:10196 | from database only | evidence db:KEGG, db:Rhea | absent from the other run | same record on the other side: r11 [solid/core] (1R,6R)-6-Hydroxy-2-succinylcyclohexa-2,4-diene-1-carboxylate -> H2O + o-succinylbenzoate
- LOST (same record solid on the other side) | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r7 | 2-Succinylbenzoate + ATP + CoA -> 2-Succinylbenzoyl-CoA + AMP + Diphosphate | enzymes menE; o-succinylbenzoic acid---CoA ligase | EC ['6.2.1.26'] | records KEGG:R04030, Rhea:RHEA:17009 | from database only | evidence db:KEGG, db:Rhea | absent from the other run | same record on the other side: r12 [solid/core] ATP + CoA + o-succinylbenzoate -> 2-Succinylbenzoyl-CoA + AMP + Diphosphate
- LOST (same record solid on the other side) | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r13 | Demethylphylloquinol + S-adenosyl-l-methionine -> H+ + Phylloquinol + S-Adenosyl-L-homocysteine | enzymes MENG, menG; demethylphylloquinol methyltransferase, demethylphylloquinol methyltransferase | EC ['2.1.1.329'] | records KEGG:R04994, PlantCyc:2.1.1.329, Rhea:RHEA:40551 | from database only | evidence db:KEGG, db:PlantCyc, db:Rhea | absent from the other run | same record on the other side: r17 [solid/core] demethylphylloquinol + S-adenosyl-Lmethionine -> H+ + Phylloquinol + S-Adenosyl-L-homocysteine
- LOST | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r15 | Geranylgeranyl diphosphate + H+ + NADPH -> NADP+ + Phytyl diphosphate | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R02063 | from database only | evidence db:KEGG | absent from the other run
- LOST | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r17 | Geranylgeranyl diphosphate + H+ + NADPH -> Dihydrogeranylgeranyl diphosphate + NADP+ | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R08754 | from database only | evidence db:KEGG | absent from the other run
- LOST | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r18 | Dihydrogeranylgeranyl diphosphate + H+ + NADPH -> NADP+ + Tetrahydrogeranylgeranyl diphosphate | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R08755 | from database only | evidence db:KEGG | absent from the other run
- LOST | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r19 | H+ + NADPH + Tetrahydrogeranylgeranyl diphosphate -> NADP+ + Phytyl diphosphate | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R08756 | from database only | evidence db:KEGG | absent from the other run

### abstract239->abstract
- GAINED | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r4 | glyoxylate -> tartronic semialdehyde | enzymes glyoxylate carboligase | EC none | records KEGG:R00013 | from paper PMID:10601204 | evidence db:KEGG, paper:PMID:10601204 | in the other run as possible/core
- GAINED | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r12 | (S)-Ureidoglycolate + NAD+ -> H+ + N-carbamoyl-2-oxoglycine + NADH | enzymes allD, ureidoglycolate dehydrogenase [NAD(P)(+)] | EC ['1.1.1.350'] | records KEGG:R02935, Rhea:RHEA:15329 | from database only | evidence db:KEGG, db:Rhea | in the other run as possible/core | same record on the other side: r11 [possible/core] (S)-Ureidoglycolate + NAD+ -> H+ + N-carbamoyl-2-oxoglycine + NADH
- LOST | r12 Allantoin Degradation (Anaerobic) (Escherichia coli) | r12 | (S)-Ureidoglycolate -> glyoxylate + Urea | enzymes none | EC ['4.3.2.3'] | records Rhea:RHEA:11304 | from database only | evidence db:Rhea | absent from the other run
- GAINED | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r15 | Geranylgeranyl diphosphate + H+ + NADPH -> NADP+ + Phytyl diphosphate | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R02063 | from database only | evidence db:KEGG | absent from the other run
- GAINED | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r17 | Geranylgeranyl diphosphate + H+ + NADPH -> Dihydrogeranylgeranyl diphosphate + NADP+ | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R08754 | from database only | evidence db:KEGG | absent from the other run
- GAINED | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r18 | Dihydrogeranylgeranyl diphosphate + H+ + NADPH -> NADP+ + Tetrahydrogeranylgeranyl diphosphate | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R08755 | from database only | evidence db:KEGG | absent from the other run
- GAINED | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r19 | H+ + NADPH + Tetrahydrogeranylgeranyl diphosphate -> NADP+ + Phytyl diphosphate | enzymes geranylgeranyl reductase | EC ['1.3.1.83'] | records KEGG:R08756 | from database only | evidence db:KEGG | absent from the other run
- LOST | r11 Phylloquinol biosynthesis (Arabidopsis thaliana) | r14 | H+ + NADH + Phylloquinone -> NAD+ + Phylloquinol | enzymes NAD(P)H dehydrogenase (quinone) | EC ['1.6.5.2'] | records KEGG:R03816 | from database only | evidence db:KEGG | absent from the other run | same record on the other side: r16 [possible/core] H+ + NADH + vitamin K1 -> NAD+ + Phylloquinol

## Closing line, after the review (main session)
Not decided, with r26 and without it: 1 better (r12), 1 worse (r11), 2 the same. A second draw of the same ABSTRACT side moves the gap at least as much as the full text did. Two of the four rows (r11, r26) had no room to improve.
Correction from the review: r12's last gap is not real. Its step is solid, and the ruler misses it because the record has HCO3- where the list has CO2, not because of direction.
