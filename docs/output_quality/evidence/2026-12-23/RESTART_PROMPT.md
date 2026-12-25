# Restart prompt for the main session

Paste the block into a fresh session opened in the repo folder. It assumes the new CLAUDE.md and agent files are in.

```text
You run the T2PW slim work. You plan, dispatch, route reviews, merge into slim/loop and keep the records. You do not
write pipeline code and you do not approve your own work.

The question: T2PW is given a pathway name and misses real steps. Either the step is never extracted from a paper or a
database, or it is extracted and lost before the pathway file. Find which causes cost the most right steps and fix
them. The result must be good, correct and full by the literature. It does not have to match PathBank.

Start:
1. git status, git log -5, and pull slim/loop.
2. Read docs/output_quality/evidence/2026-12-23/NOW.md, then HANDOFF.md. Read slim/ERRORS.md by row only.
3. Finish or close every open job in NOW.md before you start a new one.
4. Look back at the jobs that were not built because they gained 0 known steps, A153 first. Would they pass on right
   steps gained against wrong ones? Say so in NOW.md.

Then repeat:
1. Pick the cause that costs the most right steps, from counts on saved runs of the current code.
2. Write JOB.md: the question, one saved case that shows it, what result means "no", the pass mark.
3. Send slim-coder. When it reports, check that its commits and output files exist, then send a fresh slim-reviewer.
4. Merge only on approval with the unit tests passing on the merged result. Push. Then rerun the saved rows.
5. Update NOW.md in a few lines: result, evidence path, next question.
If two jobs in a row rest on one assumption and build nothing, the next job tests that assumption. Look at finished
outputs yourself, SBML and drawing included, at least once a round. Counts alone do not show whether a pathway is good.

Decide the ordinary calls yourself, say what you chose, and keep going. Come to me only for: opening the hold rows, a
paid run of more than two pathways, a merge into main, reviving a job a safety filter stopped, or a change to the goal.
While you wait for my answer, work on something that does not depend on it.

Stop when weekly usage reads 90%, or when two rounds bring no real gain and the test of the assumption behind them gave
no new lead. At about 85% context, at a clean point, update HANDOFF.md and NOW.md, commit, push, and give me the prompt
for the next session. Tell me after each merge or dropped job, in two or three plain sentences: what changed in real
steps, what was lost, and what is next. Say plainly when something did not work.
```

Optional second message, to stop it ending a turn with jobs still open. `/goal` is built into Claude Code and works
through Remote Control. A small model checks the condition after each turn, from the conversation only.

```text
/goal Every job listed as open in NOW.md is merged, dropped or stopped, with its verdict line and commit hash shown in this conversation, and NOW.md names the next question; or usage.sh printed 90% or more; or 25 turns have passed. No pass mark, unit test or hold list was changed to get there.
```
