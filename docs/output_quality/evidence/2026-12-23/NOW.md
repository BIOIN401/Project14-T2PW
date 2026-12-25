# Now: the one question

Product owner, 2026-12-24: why are reactions not extracted, or why do extracted reactions not reach the pathway? Every job sits under one of these two.
Read this first. Update it after each job. Detail: `ROUNDS.md`. State and commands: `HANDOFF.md`.

## Where the 1,450 known steps are (code `3b8e7248`, 100 rows with a known list)

827 are solid. 623 are not:

| Why | Steps | What we know |
|---|---|---|
| **A. Never extracted** | **338** | 136 have a KEGG reaction, 121 of those with a gene of the organism. 202 have none in KEGG as matched |
| only one side's compounds are in the file | 172 | 62 with a KEGG reaction and a gene |
| nothing in the run touched it | 137 | 54 with a KEGG reaction and a gene |
| both compounds in the file, never proposed | 29 | 5 with a KEGG reaction and a gene |
| **B. Extracted, not in the pathway** | **285** | |
| dashed: no gene found, or no EC to check | 59 | own map 30, search loop 16, other KEGG 13. Making them solid adds far more wrong than right, so the gene lookup itself is the lever |
| dashed: other KEGG map, gene present | 28 | job 148 took 25 of 53. The rest do not join |
| dashed: paper only, joins, other | 29 | |
| record fetched, then dropped | 91 | 44 on a map the loop opened (stopped by a safety filter, jobs 128, 150, 151) |
| in the file, written the other way round | 61 | mostly faults of the known list: 14 of 16 checked in job 140 |
| in the file under another compound identity | 17 | |

Recount: `C:/t/slimfetch/miss4/` (`p1.py`, `p2.py`, logs beside them).

## Jobs, in the order the product owner approved

| # | Job | Question | State |
|---|---|---|---|
| 1 | 153: repeated ketone step, enzyme drawn as a molecule | B, identity | merged `21b3202c`. Known steps 0, wrong steps 0: names and shapes only. Review found and closed an SBML crash |
| 2 | First 100 plant rows on `3b8e7248`, out `C:/t/slimfetch/plant/p3` | does job 148 help on unused names? | done, job 148 stays. Solid 640 to 674, thin rows 38 to 38. Of 35 new steps 27 are right and connected (77%), 6 random (2 of them wrong), 2 unclear. `PLANT_RAISED35_VERDICT.md` |
| 3 | 154: steps dashed for no gene: real gap or our lookup? | B, 59 known steps here | stopped by a safety filter, not retried. First sort of the 59, made before the stop and not checked: 21 real gaps, 17 our lookup missed a gene, 14 no EC number, 4 no enzyme, 3 other organism. No fix measured (A147) |
| 4 | 155: records cited that no search returned: how many are real? | B | do not build: 0 of 90 ids fit, the model makes them up (A148) |
| 5 | 157: where papers get lost | A | 86 rows with no paper: search returned nothing 63, relevance dropped all 19, other species 4. "X biosynthesis" is searched, X alone is skipped in 58 rows. Fix is one line (job 159) |
| 6 | 156: solid loop steps whose record is another reaction (one shared compound is enough today) | wrong steps | do not build: 432 of 459 hold every main compound; only 2 steps are solid because of a wrong record (A149) |
| 7 | 158: look a dashed step up by its molecules, ignore the cited id (product owner, Dec 24) | B | not built: 64 of 1,084 dashed steps match, 45 are copies, 1 known step, 10 right new ones. The wall is before it: 636 have a molecule with no KEGG id (A152) |
| 8 | 159: search the bare molecule name too | A | on hold. 33 rows live: with a paper 1 to 23. Review: 47 new solid steps, 33 right, 7 wrong; 18 gone, 15 of them right. Net right +18. A paper pushes out steps found without one, so job 163 first |
| 9 | 160: molecules with a short name get no id | B | not built: best safe rule gives 112 ids, 38 of 40 checked right, but 0 known steps, at most 15 right others and 16 repeats removed (A153) |
| 10 | 161: do the papers we hold state the never extracted steps? | A, 338 known steps | **No. Only 10 of 338 are stated in a paper the run held.** 146 sit in 33 rows where no paper reached extraction. The lever is finding papers, not reading them better (A154) |
| 11 | 162: the whole pathway name is searched as one exact phrase, so many names find nothing | A, part of the 146 | dropped. 27 rows live: with a paper 1 to 10, but on the 12 open rows known solid 32 to 31 and backed 37/43 to 34/48. 9 of 24 papers were about the pathway (A155) |
| 12 | 163: does a paper push out the steps we find without one? | A, 192 known steps in rows with papers | no, not where the database already gives steps: 12 rows, 0 known steps gained. It does happen in rows with no database steps (job 159) |
| 14 | 165: job 159 made safe: with no database steps, the paper adds to the no-paper pathway | A | building |
| 13 | 164: three small faults from the review of 159 (route step dropped, "light" read as H+, same molecule on both sides) | B | building |
| 15 | 166: where do the 121 never extracted steps with a KEGG gene sit? | A | measured, nothing to build: 39 rows, most on maps of other pathways that the known list pads in (glycolysis, tRNA charging, pentose phosphate). 18 of the 39 rows read no KEGG module or map. The one new rule for finding a map (the name's word inside a title's word) fits 1 row and is wrong on 5 (A161) |

The 121 steps KEGG has with a gene are not one fixable cause (job 166, A161). Do not start another map or module search for them: A52, A53, jobs 128 and 147 tried the wider forms.

## Rules in short

Keep a change only if it adds more right steps than wrong ones, or removes wrong ones, and no right step is lost without a reason. Known steps are reported, never the only reason to keep or drop. General code only. Sonnet codes, a fresh Opus reviews.
Coder prompt test, the next ten new jobs: odd numbers go to `slim-coder-old`, even to `slim-coder` (`PROMPT_TEST.md`).
Jobs a safety filter stopped stay stopped: 128, 151, 152, 154, and the check of why thin plant rows are thin.
