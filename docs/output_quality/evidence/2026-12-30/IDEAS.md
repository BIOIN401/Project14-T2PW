# Ideas for a pathway that makes its own molecule, 2026-12-30

Goal: whole pathways that make the molecule of their title, in one connected piece, with no wrong step added.
Fault: in 95 of 185 saved synthesis pathways no confirmed step makes it (job 307 in `../2026-12-29/FIX_PLAN.md`).
Angad, 2026-12-30: "Yeah money don't matter just make shit happen I believe in u test and iterate try different things". Working cap for the round, set by us: $3 of live runs. It replaces the $0.40.

## The ideas, written before any run
| | Idea | Job | Branch |
|---|---|---|---|
| A | Target first: find the database reaction that makes the title molecule in the organism, then take the pathway that holds it. The title match stays where it already holds it | 310 | STOPPED by a safety filter during the count. No result. Not retried, not tried another way |
| B | Outline first: before the search loop the model writes the route it expects. The loop sees it as a guess to check. It is never proof, and a step still needs a record or a quote | 311 | STOPPED by a safety filter while the coder was reading, before any code. Not retried, not tried another way |
| C | A and B together | 312 | not started: it needs A and B |
| D | The enzyme and gene names of the making reaction go into the paper query, beside the title | 313 | not started: it needs A |

No earlier record of B or D was found in `NOW.md`, `ERRORS.md` or `HAND_JOBS.md`. Job 71 asks the model for other names of the pathway, which is not a route.

## The test, the same for every idea
- **Ten names**, chosen by rule from the 44 finished plant rows once job 310 has counted: in list order the first 6 where a gene-backed making reaction is known and no confirmed step makes the molecule, the first 2 where a confirmed step already makes it,
  and the first 2 where no database shows the plant making it. Fewer in a class: the next class fills up.
- Old code against new, two runs each way, each run with its own model cache. The old runs are made once and serve every idea.
- Winners are run again on ten names never used, the 10 names of `C:/t/plant50/night/pair.txt` (job 309), fixed before any run.
- New confirmed steps and lost ones are labelled right, wrong, repeat or other pathway from their records by a fresh Opus reviewer who does not know the side. Labels are AI-made.

## Marks, fixed before any run
| Mark | Pass |
|---|---|
| W1 names where a confirmed step makes the title molecule in both runs, new minus old | 3 or more |
| W2 wrong confirmed steps the new side adds, different ones over both runs | at most 1 |
| W3 names where the title molecule is made AND the confirmed steps are one piece, in both runs, new minus old | 2 or more |
| W4 right confirmed steps gained minus lost, over both runs | above 0 |
| W5 the 2 names that already worked | still made in both runs |
| W6 the 2 names the plant is not shown to make | no confirmed step makes the molecule on a false record |
All six are needed. On the unused names: W1 above 0, W2 and W5 the same. A loser is dropped, gets a line in `slim/ERRORS.md`, and its code does not stay.

Limits that stay: Gemma only, weekly usage 90%, nothing loosened in what counts as confirmed, stopped jobs stay stopped, the three other held parts stay held, no search across a break in the chain.
