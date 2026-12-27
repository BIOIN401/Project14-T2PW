# Job 240: is there a free paper that says what the closed one says?

## Answer
Yes, a free full text stating the step mostly exists. A code rule that picks 3 such texts mostly does not pick the ones that state it.
Stated in a readable text: 14 of 17 rows. Passage names the row's organism: 10 of 17. Strictest reading (the passage is about that organism): 7 of 17.
Picked texts that state a missing step: 5 of 17 rows. That is not a mark, but it is what a build would get.
The marks are not called here. Mark 1 depends on what counts as "in the organism", mark 2 on who reads "on the pathway".

## Against the marks
| mark | needed | count |
|---|---|---|
| 1: rows where a readable stand-in states a missing step in the organism | at least 8 and at least 40% of 17 | 10 (59%) organism named; 14 (82%) with group statements; 7 (41%) strictest, which misses the 8 |
| 2: picked texts on the pathway | at least 75% | hand reading 16 of 20 (80%); machine name match 8 of 20 (40%) |

Mark 2, hand reading of title and abstract. Not on: 42149948 (one step), 41481442 (one step), 40469742 (one step), 34386349 (a selection-marker method).
Borderline and counted on: 38435988, 23145086 (one enzyme doing two of the row's steps), 37957387.
The machine match misses synonyms (all 3 allantoin picks scored 0 and are plainly about allantoin).

## The saved case
Row 12 (r12 of job 239): right paper 10601204 is refused to programs (NCBI efetch says so; OpenAlex PDFs not tried after a refusal).
A citing paper, 37147430 (PMC10163214), states both gap steps in E. coli.

## Population
28 rows with a right paper. Missing steps saved 2026-12-26 23:49 (missing.json), before the first search (cands.json, 2026-12-27).
- 8 rows: ruler gap 0 or no reference list and one piece: 2, 6, 11, 15, 23, 28, 35, 37.
- 2 rows: the gap or break was solid under another name, so none: 26 (hydroxybutanoyl-ACP dehydration), 34 (NABQI and NAPQI spellings).
- 18 rows with a missing step (16 ruler gaps, 2 breaks: rows 9 and 19). Right paper readable in full: 1 (row 19, taurine). Measured: 17.
  No hold row, no job 226 folder, no plant row under 3 solid steps.

## Rows (17)
"Stated": named = passage names the organism; group = mammals, plants, bacteria or none. "Pick" = a picked text states a missing step.
| row | pathway | missing | candidates | readable | stated | pick |
|---|---|---|---|---|---|---|
| 0 | Threonine and 2-oxobutanoate degradation | 4 | 60 | 12 | 1, group, weak | no |
| 1 | Phytanic acid oxidation | 1 | 60 | 9 | 1, named | yes |
| 4 | Neu5Ac, ManNAc, GlcNAc degradation | 1 | 60 | 20 | 1, named | yes |
| 7 | Retinol metabolism | 2 | 60 | 9 | 1, group | yes |
| 8 | O-antigen building blocks | 5 | 60 | 13 | 3, named | no |
| 9 | Spermidine biosynthesis | 1 | 60 | 18 | 1, named | yes |
| 10 | Anhydro-MurNAc recycling | 4 | 60 | 22 | 4, named | no (no pick) |
| 12 | Allantoin degradation, anaerobic | 2 | 60 | 16 | 2, named | yes |
| 16 | Branched-chain fatty acid oxidation | 1 | 60 | 9 | 1, group | no |
| 18 | Very long chain beta oxidation | 2 | 60 | 18 | 1, named | no (no pick) |
| 21 | LPS biosynthesis III | 10 | 60 | 16 | 0 | no (no pick) |
| 22 | Glucarate and galactarate degradation | 1 | 47 | 10 | 1, named | no (no pick) |
| 25 | Epoxysqualene biosynthesis | 1 | 60 | 14 | 1, group | no |
| 29 | Clomipramine | 3 | 60 | 12 | 2, named | no (no pick) |
| 31 | Glutamate metabolism | 2 | 60 | 16 | 2, named | no |
| 33 | Selenoamino acid metabolism | 1 | 58 | 14 | 0 | no (no pick) |
| 39 | Pterine biosynthesis | 3 | 60 | 12 | 0 | no |
Texts, PMC ids and the step each states: ROWS246.txt (14 rows, plus row 19 from its own right paper).

## What the candidates are
- 1,005 candidates over 17 rows: 240 readable, 236 refused by the publisher, 524 with no free copy found, 5 where the host did not answer twice.
- By kind (listed, readable): citing 340, 210; cited by the seed 325, 3; similar 340, 27. The stand-ins come from citing papers, because the seeds are old.
- By route: Europe PMC 206, NCBI PMC 29, OpenAlex PDF 5.
- Unpaywall was not used: it needs an email address, and the brief allows no personal details. No NCBI email or key either.
- 236 of the 240 readable texts are not among the saved runs' candidates.
- Wrong papers: 222 of 240 name fewer than two of the row's steps in title and abstract by machine match (18 name two or more). The match undercounts, see mark 2.
- Many statements are one background sentence in a paper about something else (whale isotopes, a bivalve, tumours).

## Ten rows that keep a good paper (seed 240, from j237/good.json)
Seeds: up to 3 curated-cited PMIDs from the run's database answers that name two of its solid-step names. 3 rows had none (g08, g10, g18).
On the other 7: 79 readable texts, 77 not among the run's candidates; 15 picked, 14 of them new. Whether they add steps was not measured.

## Method
- Ruler: job 196 gap (shape/gap.py). Reference list: fresh24, dev24, pb36 maps by folder, else gold file by name and organism.
- Seeds: right.json PMIDs. 20 citing, 20 cited, 20 similar, round robin over seeds, source order. Europe PMC, OpenAlex only where it listed none.
- Readable: Europe PMC XML, then NCBI efetch, then an OpenAlex PDF (5,000 characters or more, title on the page). First publisher refusal ends the paper.
- Search: the rule of kegg_papers.sentence_for over hand-written names (missing.py), then a regex second look (grep.py) and reading the place.
  The second look found row 29 step b, which the name match missed (a hyphenated spelling).
- Pick rule, fixed in screen.py before any text was read: readable texts naming at least 2 distinct compound or enzyme names of the run's
  solid steps (or the pathway name) in title and abstract, most names first, at most 3.

## Smallest change
None to build from this alone. If the reviewer's reading passes both marks, the thing to try is: take papers that cite a curated-cited paper
(citing kind only, Europe PMC) as one more source. Test first with job 246 whether the ROWS246 texts give SOLID steps: job 239 saw
30 of 39 paper steps dashed, mostly for no database record. A better pick rule is also needed (5 of 17 rows).

## Not checked
- No pipeline run, so no statement is shown to become a step, solid or not.
- Statements were read at the sentence and its neighbours, not the whole paper. At most 5 texts a step were looked at by eye, so a named-organism
  statement may sit in a text not opened. This can only raise the counts.
- Each stated step was not checked against a database record.
- Row 28 (LPS biosynthesis, PathBank 595) has no saved gold file, so it was treated as having no reference list.
- Rows without a missing step were not searched. tests/unit not run: no code changed, nothing committed.

## Assumed
- right.json seeds are a fair stand-in for what a run would know. They are not quite: job 237 chose them using the known steps.
- "Solid under another name" rows (26, 34) are my call.
- A group statement (mammals, plants, bacteria) covers the row's organism; both counts are given.

## Run notes
- wt240 unchanged (820518e8). KEGG not asked. No model call. All wrapper reports seen show 0 survivors.
- The first background read was stopped at its 2 hour limit with 281 papers left and resumed from saved state.
- Europe PMC fullTextXML answered 500 on the publisher-blocked papers seen, so the script used one retry instead of three.

## For the reviewer
Files in C:/t/slimfetch/j240: gaps.py, missing.py and missing.json, fetch.py, loop.sh, run.sh, down.py, screen.py (hits.json, counts.json),
view.py, grep.py, ctx.py, picks.py, absr.py, tail.py, ROWS246.txt. texts/, meta.json, hits.json hold paper text: never commit them.

## Corrections after the review (main session; `VERDICT240.md` holds the tables)
- Outcome: no, nothing is built. Mark 1 holds by one row (reviewer 9 of 17), but the 8-row check agreed on 6, not 7, so it is weak. Mark 2 fails: 14 of 20 picks on the pathway (70%, mark 75%), not 16 of 20.
- A picked text states a missing step in the row's organism in 2 of 17 rows, not 5 (organism left aside).
- 238 texts are readable, not 240: two hold only 13 and 27 characters.
- gaps.py loaded every file of C:/t/fast/pbgold, the reference lists of the ten hold rows among them. Only name and organism were used.
- ROWS246.txt is not to be used as it stands: the gaps of rows 10, 22 and 31 have moved in newer runs. The list in the verdict replaces it.
