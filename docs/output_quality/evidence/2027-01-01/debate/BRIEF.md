# Job 428: four-agent debate on the next step (Angad asked for it, 2027-01-01)
Folder C:/t/slimfetch/j428/. Read-only job: no code, no runs, no model or database calls, no commits, no edits outside this folder. Plain short sentences, no em dashes.

## The goal (repo CLAUDE.md, product owner)
A pathway name goes in; a pathway model, SBML and a drawing come out. A step counts when a paper or a database backs it for the species and it belongs to the pathway. Judge every change by one test: does it find more real steps of this pathway without adding wrong ones or losing right ones? Judged by docs/output_quality/evidence/2026-12-31/STANDARD.md: precision first (backed share of solid steps), connectivity (pieces, title made), no jumps (gap measure against the KEGG key); coverage reported only.

## Read (all of it, yourself)
- C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/docs/output_quality/evidence/2026-12-31/STANDARD.md
- .../2026-12-31/ROUND4.md (round 4 results)
- .../2027-01-01/ROUND5.md (round 5 results, the summary) and the j4NN_RESULT.md files beside it
- C:/t/slimfetch/j426/RESULT.md (standard set 30 to 60: the new 30 rows, scored)
- slim/ERRORS.md rows A230 to A240 only: `grep -n '^| A23[0-9] \|^| A240 ' slim/ERRORS.md`
- slim/RULES.md (the code rules a proposal must live within)

## Facts of this round that every brief must keep straight
- No wrong step came in on any of the four scored pairs (jobs 423 and 425, job 427's labels from records).
- The fix runs are at or above base once the unbacked right additions are taken out (job 427: 425a 77.71 vs 77.65, 425b 78.90 vs 78.78).
- 423b lost six right backed steps in row 501 through the loop's early stop (A240). 128 of 141 saved dry stops hold an empty answer.
- The precision scorer reads whatever KEGG answers are cached, so its counts for the same run move with the cache (3 backed steps in one morning).
- Job 426's scorer made live KEGG requests while scoring (28 of 30 rows uncached), so a score depends on when it ran. Rule (Angad): any two numbers compared must come from the same scoring pass. A proposal that compares numbers must say how it keeps to this.
- There are now two standard sets, reported apart and never averaged: the old 30 (share about 75 to 78%, largest gap 1) and the new 30 (rows 526 to 555, share 73.0% and 72.9%, largest gap 4). The new set is harder.
- Settled by Angad, not for debate: the KEGG organism map client (job 421 route 1) is being built now as job 429, and job 426's list is being merged after review. You may say what should follow job 429 under each of its possible results.
- Two identical live runs drift by about 50 solid steps each way. A change is scored as a pair on a copy of the same model cache. Arms are never averaged.
- Precision about 78% (new ruler), coverage about 87% of the KEGG key on the well-studied set.
- The backed-share mark itself is Angad's open decision. You do not rule on it. You may say what you would do under each version: (i) the mark as written, share not below base; (ii) job 427's version, no added step wrong by record and backed count not lower than base, share over judgable steps or read with about 1 point of tolerance.

## Rules for every debater
- No proposal whose effect could not be read through the 50-step drift with two pairs. Say how big you expect the effect to be and on which pair measure.
- No pathway, compound, reaction, EC, gene id or PMID added to make a row pass. Never the held-out rows.
- Cost: weekly usage is about 4%, round spend cap 9.00 (about 7.6 used). Say what your next job costs in runs.

## Late fact (job 426 review, after round 1 began)
7 of the new 30 rows repeat a pathway already used in an earlier set (526, 527, 529, 535, 537, 546, 554; C:/t/slimfetch/j426rev/VERDICT.md). The list is not merged. Angad decides between the 30 and the clean 23. Treat "the new set is harder" as resting on 30 rows of which 7 are repeats.

## Round 3 facts (2027-01-01, after round 2)
- The mark is RULED by Angad (settled input, not for debate): job 427's version is now in STANDARD.md (slim/loop 2c4e17b7). An added step fails only if its own record shows it wrong; the backed count may not fall below base on a pair unless each lost step is named with a reason; the share is over judgeable steps only, with the unjudgeable count printed beside every share. Also written: cache-replay pairs for every comparison; scores taken after fetching every answer or from a frozen cache, with the answer hash recorded.
- Job 429 (KEGG organism map client) ended NO at mark 1, pair runs not started: in a replay of 12 sample rows it backed one wrong step (504 r4 by R09737, a ubiquinone reaction; two ECs, no compound ids, one gene-bearing reaction) and 0 of the 4 right sample steps (the fresh run already held their reactions on database steps, so the repeat guard refused them). C:/t/slimfetch/j429/RESULT.md. An Opus review of that verdict is running.
- Job 430 (running now): the scorer change and a frozen-cache rescore of jobs 423, 424, 425 and 426. Its numbers are not in yet; they may move figures you rely on.
