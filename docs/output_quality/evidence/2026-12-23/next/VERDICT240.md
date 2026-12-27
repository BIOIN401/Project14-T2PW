# Job 240 review (measurement, no code change)

Verdict: APPROVE WITH CONDITIONS as a measurement. The answer to record is "no, nothing is built": mark 1 holds by one row, mark 2 fails.

Conditions
1. Record mark 2 as 14 of 20 (70%), not 16 of 20 (80%).
2. Do not run 246 from ROWS246.txt as it stands. Use the list below: the gaps of rows 10, 22 and 31 have moved in newer runs.

## 1. Eight rows, own seed (random.Random(8240) over the 17 rows)
Answers were written to BLIND.md before RESULT.md, ROWS246.txt and the coder's logs were opened.
I had read tail.py for method. It lists the coder's row texts by PMID, with no row number and no answer.
| row | mine, blind (step given to the row's organism) | coder, "named" | agree |
|---|---|---|---|
| 4 | no: 19470179 says bacteria in general; 35019771 names E. coli only for the three steps before | yes | NO |
| 8 | yes, borderline: 42759660, the route is introduced as the E. coli one | yes | yes |
| 10 | yes: 35640608, also 41992098 and 28351914 | yes | yes |
| 21 | yes, borderline: 19754149, heptose transfer to Kdo2-lipid A in E. coli mutants; enzyme and product not named | no | NO |
| 22 | yes: 39875389 | yes | yes |
| 29 | yes: 36895946 | yes | yes |
| 31 | yes: 39731543 | yes | yes |
| 33 | no | no | yes |
Agreement is 6 of 8. The brief wants 7. The two misses go in opposite directions, so the total over the eight rows is the same (6 and 6).
Leaving organism aside ("some readable text states the step") agreement is 7 of 8 (row 21).
Row 21 fails the letter of step 5 of the brief (input and output, or one of them and the enzyme). I had not applied that when I
wrote the blind answer, so I count it as a disagreement and do not change it afterwards.

## 2. Which reading is mark 1
The middle one: the passage must give the step to the row's organism.
- Step 5 of the brief says to read the place and ask "does it state the step, in which organism?". So the organism is a property of the
  statement. A sentence on mammals, plants or bacteria answers "none named". That rules out 14.
- The mark asks that the text states the step in the organism. It does not ask that the paper is about that organism. That rules out 7.
My own count under this reading, all 17 rows read from the saved texts:
| | rows | count |
|---|---|---|
| clear | 9, 10, 12, 18, 22, 29, 31 | 7 |
| borderline, counted | 1 (26858947, the paragraph is about Refsum patients), 8 | 2 |
| borderline, not counted | 39 (42052191, a route given under a drug for patients, no species named), 21 (above) | 0 |
| group statement or none | 0, 4, 7, 16, 25, 33 | 0 |
Mark 1: 9 of 17 (53%). Needed 8 and 40%. HOLDS, by one row, and it rests on at least one of rows 1 and 8. The coder's 10 included row 4.
The 8-row agreement check that guards this number was missed (6, not 7), so treat it as weak.

## 3. Mark 2
Rule fixed before the picks were read: yes, as far as files can show.
- screen.py last changed 00:17:20. screen.log holds one run, 02:31:55. picks.log is from 02:35:06.
- The name rule and its threshold of 2 were already used for cands.json at 00:03:31. Rerun today it gives the same seeds for all
  10 good rows, and the same picks for all 17 rows (rule.py).
- Titles and abstracts were on disk from 00:07. No log shows them printed before the rule was fixed. That they were not looked at cannot be proved.
Can code apply it without the answer: the pick rule, yes. The pool it picks from, no: job 237 chose the seeds using the known steps.

Definition used: step 6 of the brief, a paper is off the pathway when title and abstract name no two of its steps.
I had seen the coder's labels before making these.
| # | row | PMID | mine | coder | why |
|---|---|---|---|---|---|
| 1 | 1 | 35055171 | on | on | hydroxylase and lyase steps |
| 2 | 4 | 19470179 | on | on | NanA, NanK, NanE |
| 3 | 4 | 35019771 | on | on | same |
| 4 | 4 | 42149948 | on | OFF | the lyase step, and GlcNAc-6P to GlcN-6P is named as well (human paper) |
| 5 | 7 | 19490105 | OFF | on | one step, RPE65 |
| 6 | 7 | 42516372 | OFF | on | no step named, a review of a binding protein |
| 7 | 8 | 41481442 | off | off | one step, RmlA |
| 8 | 8 | 40469742 | off | off | one step |
| 9 | 9 | 34694486 | on | on | |
| 10 | 9 | 27126795 | on | on | |
| 11 | 9 | 32754173 | on | on | |
| 12 | 12 | 41016821 | on | on | |
| 13 | 12 | 38888336 | on | on | |
| 14 | 12 | 36384810 | on | on | |
| 15 | 16 | 35055171 | on | on | the same paper as 1 |
| 16 | 25 | 38435988 | on, borderline | on | one enzyme, two steps |
| 17 | 25 | 23145086 | on, borderline | on | same |
| 18 | 31 | 37957387 | OFF | on | names glutamine synthesis; the P5CS step is in neither the reference nor the run's solid steps |
| 19 | 31 | 34386349 | off | off | a selection-marker method |
| 20 | 39 | 42958507 | on | on | |
Mark 2: 14 of 20 (70%). Needed 75%, which is 15. FAILS, by one text.
The coder put 42149948, 41481442 and 40469742 off for naming "one step", but counted 19490105 (one step), 42516372 (none) and 37957387 (one).
One test for all 20 gives 14. A looser test, "the topic touches the pathway", would give 17 or more, but it is not what the brief wrote.
What the picks would bring: the report says a pick states a missing step in 5 of 17 rows. In the row's organism it is 2 of 17 (rows 9 and 12).
Row 1's pick is the mouse paper, not the one with patients. Rows 4 and 7 are group statements. Six rows have no pick at all.

## 4. Dropped rows and hand-written names
- Row 26: the gap step is solid as r6 of the saved run. The brief names this fault itself. Right to drop.
- Row 34: NABQI (r6, r11) and NAPQI (r7) take the same place in the run. Neither has an id in the file, so this rests on the names. Reasonable.
- No tilt: with both back in, 40% of 19 is 7.6, so 8 rows are still needed, and two more rows can only add to the count.
- missing.py was saved 23:49:05, before the first text (23:56) and before cands.json (00:03). The names steer the sentence search, not the picks.
  Their gaps only lower the count: they missed 35640608 for row 10, 42052191 for row 39 and 19754149 for row 21.

## 5. Rows for job 246
Gaps recomputed with the same ruler on the newest saved run (gapnow.py).
| row | today's gap | run | readable text | steps of the gap it states | note |
|---|---|---|---|---|---|
| 8 O-antigen building blocks, E. coli | 5: G6P, F6P, GlcN-6-P, GlcN-1-P, GlcNAc-1-P, UDP-GlcNAc | j228new/dev24_114 | PMID 35640608, PMC9177960; also 42759660, PMC13691567 | steps 3, 4, 5 (35640608 gives 4 and 5 as one GlmU statement) | 35640608 is an E. coli paper. It was a row 10 candidate, not a row 8 one |
| 10 Anhydro-MurNAc recycling, E. coli | 4: GlcNAc-6-P, GlcN-6-P, GlcN-1-P, GlcNAc-1-P, UDP-GlcNAc | j239/base and j241/base r10 | PMID 35640608, PMC9177960 | all 4 (the last two as one statement) | the coder's gap is old: AnmK and MurQ are solid now. Leave out 28351914, it covers those |
| 12 Allantoin degradation, E. coli | 2 (j241/base) or 5 (j239/base) | r12 | PMID 37147430, PMC10163214 | allantoate to ureidoglycine to ureidoglycolate | with the right paper in full, job 241 already has both steps solid (r18, r22). Useful to compare a stand-in with it |
| 18 Beta oxidation, very long chain, human | 2 | j228new/fresh24_211 | PMID 20490924, PMC2946543 | acetylcarnitine to acetyl-CoA | the other step is written wrongly in the reference list (carnitine as a product of a free acid) |
| 29 Clomipramine, human | 3 | j228new/fresh24_209 | PMID 36895946, PMC9988947 | demethylation; hydroxylation by CYP2D6, product not named | the run has 0 solid steps, so the gap is the whole pathway |
Rows 8 and 10 share one paper, so they are not two independent tests.

Not fair today
- 31: the GABA transaminase step is solid (r36 of j228new/fresh24_205). The largest gap is now the alanine and glutamylcysteine steps, which the listed texts do not state.
- 1, 4, 16, 22, 25, 33: the gap is 1. Rows 9 and 19 are breaks without a reference list.
- 0, 7: only group statements. 21: one weak sentence for 1 of 10 steps.

Would join if Angad fetched the paper by browser
| row | gap | PMID | PMC id | what its abstract holds |
|---|---|---|---|---|
| 39 Pterin biosynthesis, human | 3 | 10727395 | PMC1220924 | review of the three BH4 enzymes, among them the two that carry the gap. Today only 42052191 (PMC13116056) states one step, weakly |
| 8 (already in, would be firmer) | 5 | 8083170 | PMC196783 | E. coli GlmU, steps 4 and 5, and the mutase activity, step 3 |
Already on disk: 10601204 (row 12) and 15901686 (row 10), in C:/t/fast/j241/full/runs, used in job 241. ROWS246 still lists them as papers to fetch.
No PMC id, so only with a subscription: 2044329 (row 29, all three gap steps in outline), 10407780 (row 18).
Fetching does not help: 6414460 (row 0) and 16116091 (row 7), whose abstracts do not hold the gap steps.

## Other findings
Notes only, none blocks.
- gaps.py lines 20 to 22 load every C:/t/fast/pbgold/PW*.json to build a name index. That folder holds the reference lists of all ten hold rows
  (checked by file name only). Nothing but name and organism was used and nothing was printed, but the rule is to skip them before a file is opened.
  Fix: take the file names from the map files. The report says "no hold row" and does not mention this.
- Rows 8, 12, 16, 18, 31, 33 and 39 were measured on 22 December runs although 26 December ones exist.
- Two "full" texts hold 13 and 27 characters (11421344, 35352244). Readable is 238, not 240.
- The 7 rows of the strictest reading are not named in the report.
- The report leaves the marks uncalled. That was right for mark 1. For mark 2 the uneven test should have been seen.

## Lines
No code changed. wt240 is clean at 820518e8. t2pw_slim/ +0 -0, tests/ +0 -0. Unit tests not run for that reason.

## Not checked
- Whether any stated step becomes solid in a run.
- The nine rows outside the seed were read after the coder's report was open.
- Whether the coder saw titles before fixing the rule.
- Texts were searched with my own patterns over all saved files, then read at the place. No paper was read whole.

## For the product owner
Nothing to decide about a build. Two papers to fetch if wanted: PMC1220924 and PMC196783.

The .out files and look9.txt in this folder hold paper text. Never commit them.
