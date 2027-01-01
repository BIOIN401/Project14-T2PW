# Job 430: fix the measurement (Angad ruled 2027-01-01). Scorer code and a rescore, no pipeline change
Worktree C:/t/slimfetch/wt423 (reused; do not create or remove any worktree), branch slim/fetch-j430 from slim/loop 2c4e17b7. Scratch C:/t/slimfetch/j430/. Read first: repo CLAUDE.md, slim/RULES.md, C:/t/slimfetch/ROUND5_COMMON.md, C:/t/slimfetch/COMMON_LOOP.md KEGG section, and docs/output_quality/evidence/2026-12-31/STANDARD.md (already carries the ruling: read its precision mark and "How every comparison is measured").
Touch only slim/tests/set/ (scorer) and tests for it, plus scratch. Nothing in t2pw_slim.

## The three faults (all measurement, none pipeline)
1. The precision mark was a share of all solid steps. Now: share over judgeable steps only, with the unjudgeable count printed beside every share, always, both or neither. `tally` in tests/set/backed.py already counts "cannot" (no fail, some cannot) = unjudgeable.
2. A score moves with the cache: backed.py's main fetches live through UrllibFetcher, and job 426's scorer made live KEGG requests because 28 of 30 rows were uncached. Job 424b and job 427 read the same run 3 backed steps apart.
3. Comparisons must be cache-replay pairs (STANDARD.md): base run on a copy of the fix run's finished model cache, 0 live model calls.

## Build (small, general, in slim/tests/set/)
a. Every summary line the scorer prints (row and ALL) shows: backed / judgeable (share %), unjudgeable N, solid N, fails by part. Never a share without the unjudgeable count.
b. Scoring that cannot depend on when it ran. Two modes, one must be chosen and is printed in the output with the hash of every answer read (sorted request key plus answer text):
   - prefetch: a first pass over all given batches with live requests allowed (through the existing fetcher and the machine-wide limit), then the scored pass with live requests off;
   - frozen DIR: live requests off against a cache copy.
   In the scored pass an uncached request is a missed answer, counted and printed per row (never silently "cannot"). The mark for a good pass: 0 missed.
c. A pair report: given base and fix batches, scored in the same pass, print per set: both summary lines, backed count change, every backed step lost and every solid step added (matched by the step's reaction records and main compound keys, not by name alone: job 427 found a name-keyed diff missed a lost step), and each run's live model calls where the run records them. A pair whose base made live model calls is printed as "not a cache-replay pair".
   No monkeypatching; if the fetcher needs a live-off switch, add it where the fetcher is built. Keep backed.py under 400 lines (a new file is fine). One unit test per new pure function on literal inputs. Report lines added and removed (tests/set and tests/unit apart).

## Rescore, one pass for all (after the build passes its unit tests)
Runs (C:/t/r4/out/<run>/runs): gemma@b1, gemma@k1, gemma@b2, gemma@k2 (job 423 pairs a: b1/k1, b: b2/k2); gemma@b425a, gemma@f425a, gemma@b425b, gemma@f425b (job 425 pairs); gemma@o1, gemma@o2 (job 424's other runs); gemma@w1, gemma@w2 (job 426, new set; list on branch slim/fetch-j426, docs/output_quality/evidence/2026-12-31/standard/standard_kegg2.txt).
- Prefetch once over all 12 runs with the slim/loop scorer AND with job 424's scorer (branch slim/fetch-j424, worktree C:/t/slimfetch/wt405, read-only: run it from there, do not edit it), so the cache holds every answer either asks. Then copy the cache once (record the copy's path and the answer hash) and score all 12 runs twice from the frozen copy with each scorer. Pass 1 and pass 2 must agree on every row.
- Report apart: old 30 (501-525, 401 403 408 411 412) and new 30 (526-555); for the new set also the clean 23 (without 526, 527, 529, 535, 537, 546, 554) and the 7 repeat rows. Never averaged.
- For job 423 and job 425 pairs: the pair report under the ruled mark. Reuse the labels from records in C:/t/slimfetch/j427/RESULT.md for steps already labelled; label any new one from its record (right, real but another pathway, a repeat, wrong, unclear), and give each lost backed step its reason.
- For job 424: per run, backed / judgeable and unjudgeable under both scorers, and every step whose verdict differs, with its record label.
- For job 426: w1, w2 against b1, b2 (sets apart; this is a set, not a change).

## Marks (fixed now)
1. The scorer prints the unjudgeable count beside every share (a unit test on the summary line, and the output of the rescore shows it).
2. The scored pass makes 0 live requests and reports 0 missed answers for all 12 runs with each scorer; pass 1 and pass 2 agree on every row.
3. Unit tests pass (tests/unit), 0 survivors.
Then, not a mark of this job but its answer: for each of jobs 423, 424, 425, 426, say which precision condition of STANDARD.md it meets or fails on the frozen pass, with the figures. (Connectivity and gap marks are unchanged: carry the earlier figures, they do not depend on the scorer.)
"No": two passes disagree, or the scored pass still needs a live request. Then stop and report the cause.

## Rules
Every python run through bounded_run.py (`bash C:/t/slimfetch/run1.sh ...` or as in CLAUDE.md); pytest with its own --basetemp. No `&`, `python -`, heredoc into python. KEGG only through the machine-wide fetcher, one process at a time. No pipeline runs, no model calls. Usage reading (`bash C:/t/vis-runs/test-build/usage.sh`) at start and end. RESULT.md written as you go. Commit on slim/fetch-j430 only (stage by name, `git commit -F`), push that branch. Final report at most 15 lines: marks, lines, sha, paths, and the per-job answer.
