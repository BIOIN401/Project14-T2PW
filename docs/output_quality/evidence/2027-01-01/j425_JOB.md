# Job 425 (round 5, arm 2): the search loop stops early and loses right steps (ERRORS.md A240)
Worktree C:/t/slimfetch/wt423, branch slim/fetch-j425 (from slim/loop 2f3f0496). Scratch C:/t/slimfetch/j425/. Common rules: C:/t/slimfetch/ROUND5_COMMON.md.
Files you may change: the search loop, `slim/t2pw_slim/llm/agent*.py` and the prompt files it loads, plus tests under slim/tests/unit. Not kegg.py, not backed.py (other arms).
Fix tree for runs: C:/t/frz-0030c (yours; move it with `git -C C:/t/frz-0030c checkout --detach <sha>`). Base tree: C:/t/frz-7803b (shared, never move it).

Question: why, in row 501 (jasmonic acid, Arabidopsis) from o2's model cache, does the loop make 6 calls, propose 0 and stop ("6 searches in a row added no step"), when the base made 13 calls and proposed 14? And does a general fix keep right steps without adding wrong ones?
Saved case: C:/t/r4/out/gemma@k2/runs/501 (also k3, k4: same result from fresh copies of o2's cache, 3 of 3) against gemma@b2/runs/501. The lost steps are the six split beta-oxidation halves of M00113 (R07889/R07890, R07893/R07894, R07897/R07898). These runs were on job 423's code (0030cc2c, r5 R07887 solid); the loop log of each run is in its out folder. `MAX_DRY = 6` is at agent.py:51.
Read before building: C:/t/slimfetch/j141/ and C:/t/slimfetch/j147/ (JOB.md, RESULT.md, review) and ERRORS.md A134 (the loop ends early on "done"). Find the cause from the saved logs first and write it in RESULT.md before any code.
Settles as "no": the cause is the model's answer to a new opening state and no general rule changes it, or a fix that keeps row 501's steps adds wrong steps elsewhere.

Measurement: the saved case on 0030cc2c plus your change (frz-0030c, row 501 from a fresh copy of o2's cache), then the 30 standard rows (C:/t/r4/well.txt rows 501-525 plus 401, 403, 408, 411, 412) as two pairs: fix = slim/loop + your change, base = slim/loop on a copy of the same run's cache (see common rules). Report right steps gained and lost by row, each labelled from its record.
Pass marks (fixed now, STANDARD.md): 1. row 501 keeps the six halves with job 423's code underneath; 2. precision: backed share mean of the fix runs not below the base runs, no gained step labelled wrong; 3. pieces mean not above base, no title row lost; 4. largest gap and gaps over two not above base. Coverage reported only. Model cost reported.
