# Round 1, debater C (species evidence)

## 1. Position, from the records
- The SBML holds solid steps only. A paper step with no database record is dashed and left out (RULES.md rule 5). 451 of 864 and 453 of 852 non-side compounds sit in no solid step. 435 per run sit only in dashed steps (ROUND4.md, job 416).
- All 18 extra pieces are joined by a dashed or faded step (job 416). So connectivity is also held back by missing evidence, not by missing steps.
- Job 427 shows the backed share falls only through additions the scorer cannot back. None of them was wrong (j427_RESULT.md: 423a -0.03, 425a -0.61, 425b -0.56). A step backed by a KEGG reaction, a complete EC and a gene of the organism passes the scorer's record and species parts by construction. Species evidence is the one kind of addition that the mark as written rewards instead of punishing.
- The loop adds unbacked steps. Job 425 gained 9 steps, and only 3 passed all three parts (j425_RESULT.md table). Loop work grows the dashed pile unless evidence follows.
- Honest size of the pool (pieces/j417_RESULT.md, o1 | o2). Group A, paper only, no record: 111 | 98 steps. Group C, record but no organism gene by full EC: 104 | 104. This is a true absence: the cache holds no gene in 100 of 100 checked, and job 421 backed 0 of 10 on every route. Group E, another pathway's bigger map: 43 | 42. The `wide` variant was right about 1 in 6. So the reachable pool is group A plus a few partial-EC steps (6 | 5). It is not "half the compounds".
- Job 429 targets exactly group A. It is the right job. Route 1 backed 6 of 20, 4 right, 2 repeats, 0 wrong (j421_RESULT.md). Every other route failed: Reactome 0, BioCyc unreadable, UniRef50 4 wrong (job 422), homology 19 wrong of 150 (job 405), name lookup 3 of 114 (job 419). The H2 group (quote about another organism) already gets the KO and organism-map confirmation (lookup/quote_org.py docstring). No second pool is hiding there.

## 2. The one next job (job 430, after job 429 reports)
What job 429 must show for species work to go on. On each set, in each pair: 0 wrong and 0 repeats backed. Backed count up by at least 5 per pair on the old 30. That is above job 423's 4 steps and above the 3-step cache wobble that job 427 saw. Plus at least one piece joined or one title made, over the four pairs. If it shows less, species evidence is closed on today's sources. Write that in NOW.md and stop.
Job 430 is a census, and it changes no code. Use job 417's classify.py on job 429's four fix runs (old a, b; new a, b). Sort every remaining dashed step by reason. For group A, say which entry condition failed: no complete EC, a main compound with no id, or a repeat refused.
Marks, fixed now:
1. Build one more species client only if one reason group holds at least 10 dashed steps per run, in both runs of one set, outside C-full-EC, D and E, and has a route that already met job 421's mark (4 of 20, 0 wrong).
2. If group C with a partial EC holds at least 10 per run on the new set, the build is job 423's frame change (A238, +2 -2) on that set. Otherwise, no build.
3. If neither holds, record "species evidence closed after 429" and stop species jobs.
Cost: 0 pipeline runs, 0 model calls, 0 spend. Only the KEGG cache is read. A miss counts as "cannot" and is never fetched, so the census is one pass with no live request. Round spend is 8.23 of 9.00 before job 429 (ROUND5.md arm 4). A census is the only species step that is sure to fit under the cap after 429's eight arms.

## 3. Prediction, stated now
Job 429, old 30: +8 to +25 solid steps per pair (best guess 15), at least 75% right, 0 wrong. Backed count +6 to +16 per pair. Share +0.4 to +1.5 points on each pair. Pieces -1 to -3. New 30: the same or larger, since a paper was read in 28 and 30 of 30 rows (j426_RESULT.md).
Job 430 census, old set: C-full-EC stays 104 ± 3 per run. A falls to 80 to 95. Of what is left of A, at least 75% lack a complete EC and have a main compound with no id (job 417: 77% and 76%). No group qualifies. New set: C is again the largest group, at 30% or more of dashed steps. Partial-EC C is under 10 per run. Predicted verdict: species evidence closed after 429, with 0 spend.
Why this is readable. Job 429's pairs run on copies of one model cache. Only rows the change touches differ: 26 to 28 of 30 rows were identical in job 425's pairs, and job 423's four steps came up in both pairs. So gains are read by step identity, not against the 50-step drift of independent runs. Base and fix are scored together in one pass after both finish (j429_JOB.md scoring rule). The census reads four fixed runs from a frozen cache with no live requests, so it is one pass by construction. Its threshold (10 per run, in both runs of a set) is well above the gap between paired runs.

## 4. What would change my mind
- Job 429's replay backs a wrong step or a repeat (its own "no"). Then the route is not safe, and I move to B or D.
- Job 429 gains under 5 backed per pair on both sets. Then the lever is too small to read, and I support D (harden and write up).
- Job 429's pairs lose right steps through the loop, as many as they gain (like 423b: +4, -6, ERRORS.md A240). Then the loop comes first, and I support B.
- The census finds a group with at least 10 per run and a qualifying route. Then I argue for one more species build, not for stopping.

## 5. Under each version of the backed-share mark (I do not rule on it)
(i) As written, share not below base. Judge job 429 as its JOB.md says. Its backed-by-construction additions should lift the share. If it fails only through right steps the scorer cannot back (a main-set fail, like 525 r9 in job 425), record that and do not tune. Run the census anyway, at 0 cost, but build nothing until the mark is ruled. Under (i) with slim/loop's scorer, A238 fails by construction (A239). So under (i), mark 2 of job 430 would not be run.
(ii) Job 427's version, no added step wrong and backed count not below base. Job 429 passes on any pair with 0 wrong and no loss. Job 430's mark 2 may run. Job 423's pair a would have passed (264 to 267), and pair b would have failed (271 to 268) through the loop.

## 6. The strongest case against my position
The records say the species pool is nearly used up. C is a true absence, E is mostly other pathways, and names, homology, Reactome and BioCyc all failed. Route 1 qualified on just 10 group-A steps, 4 of them right. So job 429 may add only a handful of steps, and the loop's knock-on can lose as many right steps as a species fix gains (423b). Then the best next spend is the loop or the write-up, not more species work.
