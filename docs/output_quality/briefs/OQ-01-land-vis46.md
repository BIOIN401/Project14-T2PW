# OQ-01 (Haiku runner): finish the VIS-46 gate

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. You run tests and report numbers. You fix nothing
and you propose no patches.

## Background

VIS-46 stops the SBML layout from storing a page-sized box for a compartment that holds nothing. Its task branch is
`vis/vis46-empty-comp-glyphs-1205` at `fbc4f785`. An Opus reviewer approved it with two notes. The one gate it never
passed is the suite, which was interrupted on 2026-12-05. State is recorded in `C:/t/vis-runs/status/SM-R2.md` and
`docs/webserver/results/HANDOFF-2026-12-05.md`.

## Do

1. The orchestrator gives you a clean worktree `C:/t/oq/OQ-01` holding `oq/integration` with
   `vis/vis46-empty-comp-glyphs-1205` merged in (`--no-ff`). Confirm its head and that `git status --porcelain` is
   empty.
2. Run the suite through the queue, MINGB 4:
   `"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh oq-01 suite-oq01 5400 C:/t/vis-runs/logs/oq/suite-oq01.json 4 C:/t/vis-runs/logs/oq/suite-oq01.log -- "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/suite2.sh C:/t/oq/OQ-01 oq01`
   Use a Bash timeout longer than the queue timeout, or run it in the background and wait for the notification.
   Never let a Bash timeout kill the wrapper: that strands the heavy lock.
3. Read the counts from the log (the JSON report holds no stdout).

## Report (under 25 lines)

- the tested head and that the tree was clean;
- every `EXIT_<label>=` line and the pass counts for: smoke (expect 511), g-batch 2, g-c011 8, g-stage8 4, g-quar 24,
  eq-run 8, eq-app 14, eq-default 6, vision, web;
- `BW_EXIT` and the number of surviving processes;
- the log path;
- anything that did not match, quoted from the log. Do not interpret it.
