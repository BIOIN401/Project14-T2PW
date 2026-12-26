# Job 226: how it is scored. Written 2026-12-26 before any output was scored (a01 and h01 had finished, not opened for scoring)

The marks in JOB.md stand. Angad cleared $1 in total on 2026-12-26. JOB.md's slice of six is now only the first part.

Order: half1, half2, chunk_03, chunk_06, chunk_09, then repeats. Each part holds the same number of rows per group. Cost is read (cost.py) after each part.
If the total would pass $0.90 before the repeats, the last part is left out for all three groups.

Trees: old C:/t/frz-3b8e (3b8e7248), new C:/t/frz-222m (10db8913, same code as slim/loop d6be88b5). Same model. The two share the model cache, so an equal question gets the
equal answer on both: a difference is then the code, but the pair is not two independent draws. Both use the same database cache.
Repeats: repeat.txt, two rows per group by seed "226-repeat", each run once more on both trees with an empty model cache and the shared database cache.

Counted by script (counts, no judgement): solid steps, dashed steps, pieces (pieces2.py reader's rule and the old rule), solid steps with no place, papers used,
rows with no solid step, rows with no paper, rows where a used paper was in an earlier run.

Judged by three fresh Opus readers, one per group, who do not know which build is which (X and Y shuffled per row, seed 226, build traces removed):
- Reference chain: the row's own WikiPathways entry (refs.txt), its conversion steps in order, main chain written down BEFORE the builds are opened. If the entry holds no
  conversion chain or cannot be read, the reader says so and uses another online page, named.
- Largest gap: the longest run of reference steps in a row that no solid step covers. A solid path that leads across it by other steps closes it. No pathway at all: the gap is
  the whole chain.
- Solid steps, right or wrong: the pool of solid steps of both builds, one entry per distinct step, up to 12 per row by seed 226. The label is given to the step without saying
  which build had it, and counted for each build that holds it. Labels: right, real but another pathway and joined, real but another pathway and loose, repeat, wrong, unclear.
- Main route: right, partly, wrong, none. Then one word per row: X, Y, same, mixed.

Better means a smaller largest gap or more main stages solid and right, with no more wrong solid steps. Sign test on better against worse; same and mixed are left out and counted.
Nothing in the pipeline is changed because of what a row here shows until the job is closed, and then only as a general cause counted on other rows.

Added 11:41, before any output was scored: ChEBI did not answer in the old run of p01. A pair is fair only if both sides reached the same databases (summary.json, "databases";
hmdb.ca refuses this machine always and is left out). A side that missed a database the other reached is run again once, and the rerun is the one scored. If it still differs, the row
is scored and reported apart.
