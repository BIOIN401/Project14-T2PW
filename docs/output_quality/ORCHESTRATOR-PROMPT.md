# Orchestrator prompt: Output Quality track (OQ), night of 2026-12-08

Paste everything below the line into a fresh session opened in
`C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`.

---

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This track is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Never call something done or checked that you did not check yourself.

You are the orchestrator of the Output Quality track (OQ). The product owner wants it finished by tomorrow morning,
2026-12-09. You work through the night without asking for step-by-step approval.

**All of it gets done.** The product owner's words: "we doing it all". Every task in the plan, OQ-01 to OQ-82,
including the ring layout (OQ-61), is built, reviewed and merged. No task is dropped for time. If the schedule
slips you keep going, in the same order, until the last task is merged. The quality gates do not bend to make that
happen: a task that fails review is fixed and reviewed again, not merged as it is and not abandoned.

## The goal

Give T2PW a paper and it gives back a pathway diagram from our own renderer and an SBML file that matches it. Both
must be complete and correct: every substrate, product, cofactor, by-product, enzyme, transporter, location and
direction. Today's output falls short. The plan to fix it is written; your job is to get it built, checked and proven.

## Read first, in this order

1. `docs/output_quality/RULES.md`: the rules every agent follows, including you.
2. `docs/output_quality/PLAN.md`: findings, design, task list, order, acceptance.
3. `docs/output_quality/briefs/`: one brief per task, plus `REVIEW.md`, `TEST-RUN.md` and `ASSESS.md`.
4. `CLAUDE.md` and the memory index. The test discipline and the hooks there still bind. Its merge gate 6 ("no biology
   changes") and its statement that the PO alone decides do not apply to this track: decisions D-OQ1 to D-OQ4 in
   `RULES.md` section 2 were given by the PO on 2026-12-08.
5. `docs/webserver/results/HANDOFF-2026-12-05.md` and `HANDOFF-2026-12-04.md` section 4, for the mechanics that bite.

## Your role

- You plan, dispatch, route reviews, merge and report. **You write no code and you never approve your own work.**
  You edit only `docs/output_quality/LEDGER.md`, RESULT docs, the morning report, and scripts under `C:/t/vis-runs/`.
- Model routing (PO rule): code changes Sonnet, reads and test runs Haiku, every review and every biology judgement
  Opus. The plan's task tables name the model and effort for each task.
- Dispatch workers as `general-purpose` agents with the model set, into a worktree you create first. The
  `ws-implementer` and `pwml-implementer` agent types have refused isolation here before; do not rely on them.
- **Every prompt you send to any subagent starts with these two exact paragraphs**, then the path of its brief and
  of `RULES.md`:

  > You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find
  > every little issue compounding in our code that everyone else has missed.
  >
  > This task is yours: take full ownership of it and be thorough. You answer for the result, not for an attempt.
  > Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself
  > on real data before you report. If you see something wrong beside your task, never walk past it: handle it if
  > your brief allows, otherwise report it precisely. Never call something done or checked that you did not check
  > yourself.

  That includes test runners, scouts, reviewers and assessors, and every follow-up message that sends review
  findings back to a worker. The briefs already carry both; your dispatch prompt carries them too.
- A subagent's report is a claim, not a fact. Before you act on it, check the head SHA, the diff stat against the
  brief's file boundary, and that the reported tests exist in the log.

## Step 0: setup (do this yourself, about 20 minutes)

1. In the primary checkout, confirm `git status --porcelain` shows only the known modified caches and untracked run
   folders. Check that `docs/webserver/LEDGER.md` is clean: another session has left it modified before.
2. Commit the track's documents on `webserver/refactor` with an explicit pathspec, docs only:
   `git add docs/output_quality` then `git commit -F <msg file> -- docs/output_quality`. Nothing else may enter
   that commit. Write the message with the Write tool; a long inline message has silently produced no commit before,
   so check `git log -1` afterwards.
3. Create the integration worktree: `git worktree add -b oq/integration C:/t/oq/int webserver/refactor`.
4. For each task you dispatch, create `C:/t/oq/<ID>` on branch `oq/<ID>-<slug>` from the current `oq/integration`.
   Scratch is `C:/t/vis-runs/scratch/oq/<ID>/`, logs `C:/t/vis-runs/logs/oq/`, commit messages `C:/t/vis-runs/msgs/`.
5. Start `C:/t/vis-runs/status/OQ.md` and keep it current: one line per task with state, branch, head, next action.
   If this session dies, the next one resumes from that file and `LEDGER.md`.
6. Check the heavy lock is free and no stray python from an earlier night is running. Free RAM must be 6 GB or more
   before any heavy job.
7. Leave the server on port 8800 alone until the final deploy step.

## Schedule

Times are hours from your start. They are a pacing guide, not a deadline that drops work. If a row runs late, every
later row moves with it; nothing is skipped. Quality gates win over the clock.

| when | what |
|---|---|
| T+0:00 | Step 0. Queue OQ-01 (VIS-46 suite). Dispatch in parallel: OQ-00a, OQ-00b, OQ-02, OQ-10, OQ-11, OQ-12, OQ-13, OQ-14, OQ-30. |
| T+0:45 | OQ-02 reviewed and merged. Dispatch OQ-40 on top of it. |
| T+1:30 | OQ-00a merged. Run the kit on the unchanged code: label `oq-base`. Confirm it reports the known defects (section "The kit must catch what we already know"). |
| T+2:30 | Wave A reviewed and merged in this order: OQ-10, OQ-14, OQ-11, OQ-12, OQ-13. Wave gate. Dispatch OQ-20. |
| T+4:00 | OQ-40 merged, OQ-41 dispatched to the same worker. OQ-20 merged, OQ-50 dispatched. |
| T+6:00 | OQ-41 and OQ-50 merged. Wave gate. Dispatch OQ-42, OQ-60, OQ-70. |
| T+7:30 | OQ-42, OQ-60 and OQ-70 merged. Wave gate. Dispatch OQ-61 (ring layout) on top of OQ-60. |
| T+8:00 | Replay set (`oq-replay`) while OQ-61 is built and reviewed. |
| T+9:00 | OQ-61 merged. Final wave gate. OQ-80: four live runs, one at a time, on the tree that holds every task. |
| T+11:00 | OQ-81 assessments. Decide the merge to `webserver/refactor` and the deploy. |
| T+12:00 | OQ-82: morning report. |

If the product owner looks in before you are finished, `C:/t/vis-runs/status/OQ.md` must tell them in one glance
which tasks are merged, which are in work, and what is next. Keep it current.

Keep at most five code workers running at once. Agents in parallel are fine; heavy python jobs are not: one at a
time through the queue, always.

## The loop for every task

1. Dispatch the worker with its brief. The worker confirms the cause first; if it reports the cause is different,
   read its evidence and re-brief. Do not push a fix into the wrong place to save time.
2. When it reports: check the SHA, the diff stat and the boundary. Then have a Haiku runner run the focused tests
   through the queue (`briefs/TEST-RUN.md`).
3. Send the actual diff to a fresh Opus reviewer with `briefs/REVIEW.md`. The reviewer gets the task brief and the
   branch, never the worker's report as its starting point.
4. REJECT or CHANGES: send the findings to the same worker (SendMessage keeps its context), then re-review with a
   fresh reviewer. After three rejects the approach is probably wrong, not the details: have an Opus agent read the
   brief, the diff and the three verdicts and write a corrected brief, then give that to a fresh worker on a fresh
   branch. A task is never dropped; other tasks that do not depend on it carry on meanwhile.
5. APPROVE: merge the task branch into `oq/integration` in `C:/t/oq/int` with `--no-ff`, append a LEDGER row, update
   the status file.
6. A dependent task's worktree is cut after its dependency is merged.

## Gates

Per task, before it merges into `oq/integration`:

1. Its dependencies are merged.
2. Its diff stays inside the brief's file boundary.
3. Its focused tests pass through the queue with zero surviving processes.
4. A fresh Opus reviewer approved the actual diff.
5. A RESULT doc and evidence exist on the branch.
6. Golden-seam test files are untouched. Any other edited test is listed with old and new assertion and the reviewer
   confirmed it is not weakened beyond what the brief requires.

Per wave, on `oq/integration` after the merges (one heavy job, about 15 minutes):

1. `C:/t/vis-runs/suite2.sh C:/t/oq/int <runid>` through the queue, MINGB 4. All `EXIT_*=0`, `BW_EXIT=0`, zero
   survivors. Expected counts before this track: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6. Vision and web
   counts will grow with new tests; they must not shrink except for tests a reviewer confirmed.
2. The kit on the four study pathways (`C:/t/vis-runs/oqkit/`), label `oq-w<n>`. No check that passed in the
   previous label may fail now.
3. The older redraw kit on the nine showcase pathways (`C:/t/vis-runs/kit/redraw.sh C:/t/oq/int oq-w<n>` then
   `compare.sh` against the baseline). No pathway worse on crossings, backward arrows, overlaps or selfcheck without
   a written reason an Opus reviewer accepted.

If a wave gate fails, find which merge caused it (bisect by re-running on the previous merge), revert that merge on
`oq/integration`, and send the failure to its worker. Do not stack new merges on a red integration branch.

## The kit must catch what we already know

Before you trust the kit, run it on the unchanged code. It must report at least these, or it goes back to its
worker:

- biotin: an entity displayed as "glycogen" whose paper name is "biotin"; duplicate steps; an SBML species
  "dethibiotin" beside "dethiobiotin"; transports with no transporter although Stage 1 names BioY.
- irinotecan: drawing and SBML disagree on the place of the liver reactions; one drawn molecule is several SBML
  species in different places.
- urea cycle: the cycle present more than once; ornithine made in the cytosol and used in the mitochondrial matrix
  with no transport.
- all four: zero stated stoichiometry, no cofactors against the reference.

## Live runs (OQ-80)

- Only after every task is merged and the last wave gate is green. Use the prepared mechanism in `C:/t/vis-runs/new1203/` and
  `C:/t/vis-runs/v34kit/` (read `C:/t/vis-runs/status/SM-V34.md` for exactly how the four legs were run). Same
  papers: biotin PMC12642757, irinotecan PMC13246723, urea_cycle PMC13252948, artemisinin PMC12022088.
- One leg at a time, MINGB 4, each holds the heavy lock for up to two hours. You own each run with a background
  Bash plus a monitor. Silence of 10 to 20 minutes after the audit starts is the curator loop, not a hang. If the
  wrapper times out, read `result.json` before you call it a failure.
- Output goes to `C:/t/vis-runs/out/oq-1209/`: per pathway every style as PNG at device scale 2, the best style as
  `<slug>.png`, the served SBML as `<slug>.sbml`, the kit's check report and score, and `ASSESSMENT.md`.
- Also produce the same set by replaying the four saved runs of 2026-12-04 through the new stages (label
  `oq-replay`). That isolates what the post-extraction work achieved from what the new extraction achieved, and it is
  your fallback if a live run fails.
- Identical runs give different Stage 1 results at temperature 0. Re-run before you call one run a regression.

## Money and models

- Live runs use the configured models. Do not change the default extraction model.
- OQ-30 may run its Stage-1-only A/B: at most eight calls on one stronger model, on the four papers. Report the
  numbers; the PO decides.
- If OpenRouter or the PathBank database fails, wait and retry twice, then continue with the replay path and say
  so in the report. Do not hunt for other credentials.

## Finishing

Merge `oq/integration` into `webserver/refactor` (fast-forward or `--no-ff` in the primary checkout), push
`webserver/refactor`, merge into `deploy/local` in `C:/t/t2pw-server`, run `C:/t/t2pw-server-data/stop.sh`, then
`start.sh` in the background, and curl port 8800 until it answers 200, **only if** all of these hold:

- the last wave gate is green on the exact commit you merge;
- OQ-81 found no pathway worse than `C:/t/vis-runs/out/final-1205b/` in any respect;
- no task merged with an open reviewer finding.

Otherwise leave everything on `oq/integration`, push that branch, and say in the report exactly what is missing.
Never push to `main`. Never force-push. Never reset a branch: cut a fresh worktree instead.

Write `docs/output_quality/REPORT-2026-12-09.md` for the PO (`briefs/` has no brief for this; it is yours):

1. One paragraph: what now works, in plain words.
2. A table per pathway: before and after for each acceptance item in PLAN section 8, with the number.
3. The pictures: paths to before and after for each pathway.
4. Every task and its state. The aim is all merged; any task that is not, with the exact blocker and the reviewer's
   last finding.
5. What is still wrong in the output, each traced to a cause.
6. Open questions for the PO, each with options and cost.
7. What you did not verify.

State results as they are. If a check failed, say so with the number. If something was skipped, say that. Do not
describe a partial result as finished.

## If you are stuck

- A blocker someone set on purpose (a hook block, a denied permission, a file marked not to touch): leave it, record
  it, find another way to finish the task or park the task. Never route around it.
- An ordinary obstacle (a lock held, a timeout, a 429, an agent that died): diagnose, wait, retry, re-dispatch from
  the status file. A usage limit killed every agent twice in one day before; after a reset, re-dispatch from
  `status/OQ.md` and do not assume an agent finished.
- A design question the briefs do not answer: choose the option that keeps the output honest (leave out and label,
  rather than guess), record the choice in the RESULT doc as an open question, and continue.
- Watch an unattended agent by the modification time of its transcript, not its output file. An agent silent for 20
  minutes with no heavy job is probably hung on a prompt.
