# CLAUDE.md: T2PW slim

**Goal (product owner, 2026-12-22).** A pathway name goes in. A pathway model, SBML and a drawing come out, running
locally on Windows. A step counts when a paper or a database backs it for the species and it belongs to the pathway.
Matching PathBank is no longer the target. The model keeps updating one working pathway file, with light checks on each
addition. Judge every change by one test: does it find more real steps of this pathway without adding wrong ones or losing
right ones? Count steps gained and lost, each labelled from a record: right, real but another pathway, a repeat, wrong or
unclear. Beside that, report **backed** (solid steps that hold up) and **covered** (known steps found). The known list comes
mostly from PathBank, so covered is a ruler and not a gate: "0 known steps" alone never drops a change that adds right steps.

We work only in `slim/`. The old package (`src/t2pw/`), the web-server track and the PWML sprint are
closed; their rules are in `docs/webserver/CLAUDE_OLD.md` and `docs/pwml_recovery_sprint/`.

## Read first

| File | Why |
|---|---|
| `slim/RULES.md` | The standing rules. Read before any code change |
| `slim/ERRORS.md` | Known errors by cause. Large, with very long lines: read by row (`grep -n '^| A42 '`) |
| newest `docs/output_quality/evidence/<date>/HANDOFF.md` | State, scores, open decisions, next step |
| `slim/README.md` | What a run does, settings, commands |
| `slim/jobs/` | Past job and reviewer rule files. The standing part is now in `.claude/agents/slim-*.md` |

## How work runs

- Integration branch: `slim/loop` (from `slim/build-kdfkfd`, 2026-12-22). Each job: branch `slim/fetch-jNN`, worktree `C:/t/slimfetch/wtNN`,
  scratch `C:/t/slimfetch/jNN/` (brief `JOB.md`, record `RESULT.md`), review `C:/t/slimfetch/jNNrev/VERDICT.md`.
- Up to four `slim-coder` (Sonnet) at once, on jobs that touch different files. Jobs on the same file run in order. Two fresh
  `slim-reviewer` (Opus) share them, two jobs each, one verdict per job. A reviewer never directs the coder whose work it
  judges: the main session dispatches both. No agents that wait or poll.
- Before a coder starts, `JOB.md` holds the question from `NOW.md` it answers, one saved case that shows the fault, what
  result would settle it as "no", and the pass mark. The pass mark is not changed after the result is seen.
- Two jobs in a row that rest on the same assumption and build nothing: stop, write the assumption in `NOW.md` in one
  sentence, and make the next job a test of it.
- Dispatch prompts give the brief's path and what only you know. No praise, no "find every issue".
- The main session creates the worktree, routes the review, merges, pushes, and records scores. It does not
  approve its own code. Merge only after the reviewer approves the diff and the unit tests pass on the result.
- Weekly usage stop: 90%, a ceiling and not a target (two other repos share it). `C:/t/fast/row.sh` line 10 may still hold
  an older, lower stop: set it to 90. Report the reading with each job. Check `bash C:/t/vis-runs/test-build/usage.sh` before each job and each batch row.
- A job that a safety filter stopped stays stopped. Do not retry it, reword it or move it to another model. Record it.
- `git worktree remove` and `prune` are denied to Claude. Angad clears old worktrees.

## Code rules

- General: no pathway, compound, reaction, EC, gene id or PMID added to make a row pass, in code, a list, a
  regex or a prompt. Never tune on the held-out rows (`C:/t/fast/hold10.txt`): totals only, at checkpoints.
- Small: reuse, delete what a change replaces. Report lines added and removed, `t2pw_slim/` and `tests/` apart.
- No file over 400 lines. Only `config.py` reads the environment. Nothing imports `t2pw`.
- No mocks, fake replies or monkeypatching. Unit tests use pure functions on literal inputs; behaviour is
  proved by replays of saved runs and by real runs.
- Correctness: no new gold files. Compare finished output with online references. If a page cannot be read,
  say so; never judge from memory. No quoted paper text in replies. Plain short sentences, no em dashes.

## Safety rules (unbounded runs once filled this machine's memory)

- Every test, replay and pipeline run goes through `docs/pwml_recovery_sprint/evidence/bounded_run.py`, with
  zero surviving processes. pytest also needs `--basetemp` with its parent created first. Never `-n auto`.
- No `&`, `nohup`, `Start-Process`, `python -` or heredoc into python. Long jobs: the Bash tool's
  `run_in_background`. Kill only exact PIDs your job created, never python by name.
- Never open, print or copy `.env` or a key. Never commit `.env`, or the caches under `data/`, `out/`,
  `outputs/`, `tmp/` (tracked and always dirty). Stage files by name, never `git commit -a`.
- KEGG requests follow the KEGG section of `C:/t/slimfetch/COMMON_LOOP.md`: one limit for the whole machine. No agent,
  script or skill calls KEGG around it.
- `.claude/hooks/guard.py` enforces part of this. It matches text, so a harmless command that names pytest or
  `python -` can be blocked: use Read, Grep or Write, and `git commit -F <file>`. Never route around a real block.

## Commands (Bash, from the repo root)

```bash
M=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW; PY=$M/slim/.venv/Scripts/python.exe
WT=$M   # or a worktree. PYTHONPATH and --cwd must both name it, or the wrong tree is tested.

# unit tests (about 10 s)
mkdir -p C:/t/unit
PYTHONPATH=$WT/slim PYTHONUTF8=1 $PY $M/docs/pwml_recovery_sprint/evidence/bounded_run.py --label unit \
  --timeout 300 --cwd $WT/slim --json C:/t/unit/unit.json -- $PY -m pytest -q --basetemp=C:/t/unit/pt tests/unit

# frozen worktree for a batch, then the batch: 4 rows at once, each row wrapped, finished rows skipped
git worktree add --detach C:/t/frz-<sha4> <sha>
bash C:/t/fast/par2.sh C:/t/fast/fast12.txt C:/t/fast/<out> C:/t/frz-<sha4> 4
# two batches side by side: set PAR_TOTAL to the total number of rows running

# scores
$PY C:/t/fast/fastscore.py C:/t/fast/<out> [C:/t/fast/<baseline>]              # s_ and p_ rows, every changed step
$PY C:/t/fast/pbscore.py C:/t/fast/<out>/runs C:/t/fast/pb36_map.csv [--hold]   # PathBank rows, folders 1 to 36
```

Copies of these scripts and sets: `docs/output_quality/evidence/2026-12-21/fast/`. Identical runs can differ at
temperature 0: rerun before calling one run a regression. An LLM cache hit makes a code-only rerun cheap.

## Records

Scores, reviews and verdicts go in `docs/output_quality/evidence/<date>/`. A fault goes in `slim/ERRORS.md` as one
row. Docs-only commits stay apart from code commits. Push often.
