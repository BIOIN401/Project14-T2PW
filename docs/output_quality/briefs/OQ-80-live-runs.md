# OQ-80 (Haiku runner, owned by the orchestrator): four live runs and the final output set

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. You run things and report numbers. You fix nothing
and you propose no patches. If something fails, report exactly what the log says.

## Goal

Produce the final pictures and SBML for the product owner from the merged code, two ways:

- **replay**: the four saved runs of 2026-12-04 passed through the new stages. No LLM. This shows what the work
  after extraction achieved.
- **live**: the four papers run again from the paper text. This shows the whole pipeline, including the new
  extraction and the mapping fixes that a replay cannot show.

## Inputs

- The tree to test: the orchestrator gives you a clean worktree of `oq/integration` and its head SHA. Confirm both
  and that `git status --porcelain` is empty before you start.
- Papers: biotin PMC12642757, irinotecan PMC13246723, urea_cycle PMC13252948, artemisinin PMC12022088.
- How the four legs were run last time: `C:/t/vis-runs/status/SM-V34.md`, `C:/t/vis-runs/new1203/README.md`,
  `C:/t/vis-runs/new1203/night.sh` and `C:/t/vis-runs/v34kit/`. Use the same mechanism with the new tree. Do not
  invent a new way to start a run.

## Do

1. **Replay set.** `"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/oqkit/oq.sh <tree> oq-replay`. One queued
   heavy job.
2. **Live runs, one at a time**, MINGB 4, each through the queue. A leg may hold the heavy lock for up to two hours.
   - Run each in the background and wait for the notification. Never let a Bash timeout kill the wrapper: that
     strands the heavy lock.
   - Ten to twenty minutes of silence after the audit starts is the curator loop, not a hang.
   - If the wrapper reports a timeout, read the leg's `result.json` and `LEG_TERMINAL.json` before you call it a
     failure.
   - Order: irinotecan (fastest last time, 16 minutes), biotin, artemisinin, urea_cycle.
   - If a leg fails, record the failure and go on to the next. Retry a failed leg once at the end if time allows.
3. **Live set.** Write a runs file listing each slug and its new run directory, then
   `oq.sh <tree> oq-live <runs-file>`.
4. **Collect** into `C:/t/vis-runs/out/oq-1209/`:
   - `replay/` and `live/`, each with `png/<slug>_<style>.png`, `<slug>.sbml`, `<slug>/checks.json`,
     `<slug>/score.json` and the kit's `summary.md`;
   - `before/`: a copy of `C:/t/vis-runs/out/final-1205b/png/` and its four `.sbml` files;
   - `HEAD.txt`: the tree, its SHA, the date.
5. **Compare.** `oq_compare.sh` for `oq-base` against `oq-replay`, and `oq-replay` against `oq-live`.

## Report (under 40 lines)

- the tested SHA and that the tree was clean;
- per live leg: pass or fail, wall time, time per stage from `LEG_TRACE.jsonl`, the run directory;
- per pathway and per set (before, replay, live): each acceptance number from the kit's `summary.md`, copied, not
  paraphrased;
- every check that fails, quoted;
- `BW_EXIT` of each job and the number of surviving processes;
- paths to everything.

Do not say whether a result is good. The assessor (OQ-81) and the orchestrator judge that.
