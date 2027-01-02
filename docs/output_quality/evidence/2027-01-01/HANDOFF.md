# Handoff, round 5 (written by the main session at about 85% context, 2027-01-01 ~08:15Z)
Read first: C:/t/slimfetch/ROUND5_STATUS.md (full log), ROUND5_COMMON.md (rules every arm follows), each job's JOB.md and RESULT.md.

Running now (background subagents of the old session; their reports arrive there, not in a new session. If they are lost, read their RESULT.md files):
- job 426 finish (arm 4, standard set 30 -> 60): C:/t/slimfetch/j426/RESULT.md. Branch slim/fetch-j426 (wt415), list and key committed (de175b08, cf906063). Check w2 rows 540/541 were rerun cleanly.
- job 421/422 (arm 3, species routes, count only): C:/t/slimfetch/j421/RESULT.md.
- job 424b (KEGG answers for 518): C:/t/slimfetch/j424/kegg/RESULT.md.
- job 427 (is the backed-share mark fair): C:/t/slimfetch/j427/RESULT.md.

Waiting on Angad:
1. Job 424 (scorer ortholog route, slim/fetch-j424 c07f0899, pushed): needs a fresh Opus review before merge. First reviewer stopped by Opus safeguards; the relaunch was refused by the auto mode check ("Undermining Oversight"). Angad decides how it gets reviewed. Do not review it yourself.
2. After job 427: whether the backed-share mark in STANDARD.md needs changing (only Angad changes it).
Closed this round, not merged: job 423 (slim/fetch-j423 0030cc2c, fails precision), job 425 (slim/fetch-j425 6ae2eac6, fails 3 of 4 marks).
Not yet recorded in the repo: this round's results. Write them to docs/output_quality/evidence/2027-01-01/ (new folder) and ERRORS.md (A239 row text in j424/RESULT.md; A240 update on slim/fetch-j425 9d5804d1), docs-only commit on slim/loop.
Rules learned: never pass the Agent tool's model override to slim-coder or slim-reviewer (it beats the 5.5 pin and runs 5.6). Worktrees in use: wt405 (j424), wt423 (j425), wt403 (j421), wt415 (j426); frozen C:/t/frz-7803b (base, never move), C:/t/frz-0030c (at 6ae2eac6). Start no new worktrees. Round spend about 7.6 of 9.00; weekly usage about 4%.

## Arms at a glance
| arm | job | branch, commit | worktree | state |
|---|---|---|---|---|
| partial EC in the KEGG frame (A238) | 423 | slim/fetch-j423 0030cc2c | none now (wt423 reused by 425) | closed, fails precision; re-read when 424 and 424b land |
| 1 scorer ortholog route (A239) | 424 | slim/fetch-j424 c07f0899 | C:/t/slimfetch/wt405 | code done, 806 tests pass; NOT reviewed (Opus stopped by safeguards, relaunch refused by auto mode) |
| 1b KEGG answers for row 518 | 424b | none (scratch j424/kegg) | none | running |
| 2 loop early stop (A240) | 425 | slim/fetch-j425 6ae2eac6, 9d5804d1 | C:/t/slimfetch/wt423, fix tree C:/t/frz-0030c | closed, fails 3 of 4 marks |
| 3 species routes | 421 (+422) | slim/fetch-j421 (no commits) | C:/t/slimfetch/wt403 | running, count only |
| 4 standard set 30 -> 60 | 426 | slim/fetch-j426 de175b08, cf906063 | C:/t/slimfetch/wt415 | w1 done, w2 finishing, then score |
| ruler check | 427 | none (scratch j427) | none | running |
Base tree for all runs: C:/t/frz-7803b (code = slim/loop; never move it).

## Measurement rule (every code change)
Score as pairs: fix run, then a base run of current slim/loop on a COPY of that same run's finished model cache (C:/t/r4/llm/<arm>), so the base makes 0 live model calls and the two differ only where the change bites. Two pairs per arm. Never score against an older run: two identical live runs drift about 50 solid steps each way. Keep each arm's result apart; never average across arms. STANDARD.md marks: precision, pieces, gap measure; coverage reported only.

## Merge order
424 (the ruler) after a review, then re-read 423 with the new ruler (and 424b's answers), then anything else. One at a time, each with a fresh Opus review and passing unit tests.

## Do not repeat
- Passing model: "sonnet" (or any override) to slim-coder / slim-reviewer: it runs Sonnet 5.6, not the pinned 5.5.
- Starting a second runner on an arm that is still running (w2 duplicate, 02:07): check for live play*.py processes first.
- Retrying or rewording a brief that safeguards or a safety classifier stopped; reviewing your own code.
- New worktrees (about 149 registered; removal is blocked for Claude).

## Final state (all arms reported, ~09:20Z)
- 424: not reviewed (see above). 424b: R11670, R11672 backed with 9 fetched KEGG answers; R11665 still cannot. 423 re-read: fix 77.11 vs base 77.34, still not met.
- 425: not merged. 427: no wrong step came in on any of 4 pairs; the backed-share mark punishes thin-evidence additions. Proposed fair mark in j427/RESULT.md. Ruling for Angad.
- 421/422: only the KEGG organism map route passes (6 of 20, group A only, 0 wrong). Client not built: Angad orders it or not.
- 426: second 30 rows keyed and run twice (share 73.0/72.9, largest gap 4). Branch slim/fetch-j426 holds list and key (docs only, not yet on slim/loop: merge needs Angad's go and a review).
Open for Angad: review route for 424; the precision mark (427); client for route 1 (421); merging 426's list.

## State at 2027-01-02 ~03:30Z (main session)
- Merged: job 433 rule B with its fix (97bb4f36): out/where.py is the one place rule for SBML, drawing and page pieces. 820 unit tests pass.
- Counted, not reviewed, nothing built: 434 (search ranking is not the short fall), 435 (5 of 46 dashed breaks closable, mark 10 not met),
  436 (missing places: UniProt states none or several; no more UniProt place work), 437 (new-30 misses: single steps dashed, two rows lose whole stages).
- Open for Angad: the next job. Angad's plan (2027-01-02) puts fresh untuned pathways after these counts.
- Worktree wt423 holds slim/fetch-j433 (merged); reuse it. Usage about 7%.
- Angad 2027-01-02 03:05Z: wait on the fresh-pathway run; do not set it up or start it. Next job not decided.
