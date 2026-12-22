You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Common rules for slim jobs 39 to 43 (coders)

## Setup
- MAIN = `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`. The slim pipeline lives in `MAIN/slim`. Read `slim/RULES.md`, `slim/README.md` and `slim/ERRORS.md` first.
- Your worktree is `C:/t/slimfetch/wtNN`, on branch `slim/fetch-jNN`, cut from `slim/build-kdfkfd` at 078f2293. Your scratch folder is `C:/t/slimfetch/jNN/`. Work and commit only in your worktree, and edit only files under `slim/`. Never touch MAIN's checkout, another job's worktree, or the scratch folder of another job.
- Python: `MAIN/slim/.venv/Scripts/python.exe`. Set `PYTHONPATH=C:/t/slimfetch/wtNN/slim`, `SLIM_CACHE_DIR=MAIN/slim/.cache` and `PYTHONUTF8=1`.
- Live runs need the settings file. Pass `--env-file C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim/.env` to the CLI. **Never open, read, print, grep or copy `.env`**, and never print or log any key or password, or any part of one.
- Background reading:
  - `MAIN/docs/output_quality/evidence/2026-12-19/live-checks/JOB38_STUCK_AT_64.md`
  - `job38_misses.csv`, in the same folder: every miss of the latest run, with its stage and cause
  - `JOB37_MISSING_VS_UNUSED.md`, in the same folder
  - The latest scored run is **final36**: 187/292 found, 259 extras, 25 rows passing. Its run folders are the `run=` paths in `final36.out`, in that same folder.
  - Job 38's replay tools are in `C:/t/slimfetch/j38/`: `lib.py`, `base.py`, `cand.py`, `scorer_probe2.py`. `cand.py` flips chosen `possible` steps in the saved `pathway.json` files and rescores them with the real scorer. Copy them into your scratch folder; do not edit them in place.

## Rules (binding)
- `slim/RULES.md`:
  - no file over 400 lines;
  - nothing imports `t2pw`;
  - only `config.py` reads the environment;
  - nothing is dropped (a demoted step becomes `possible`; it is never deleted);
  - every element has a source;
  - the paper wins;
  - a setting changes a limit, never which rules apply;
  - every database call stays;
  - a check records its verdict on the element (rule 9).
- `run.py` is at 396 lines. Do not add more than one line to it. Put new logic in your own module, called from an existing stage.
- **No mocked tests.** That means no fake replies, no monkeypatching of network calls, no FakeFetcher and no recorded-reply fixtures. Unit tests may only test pure functions on literal inputs. Prove behaviour with real runs and with replays of the saved final36 `pathway.json` files.
- Never use `python -` with stdin or a heredoc. Write each script to a file in your scratch folder and run it by path.
- Run every test, replay and pipeline run through the bounded wrapper:
  `MAIN/slim/.venv/Scripts/python.exe MAIN/docs/pwml_recovery_sprint/evidence/bounded_run.py --label <l> --timeout <s> --cwd C:/t/slimfetch/wtNN/slim --json C:/t/slimfetch/jNN/<l>.json -- <python> ...`
  Pytest needs `--basetemp=C:/t/jNN/<short>`, and you create its parent folder first. Never pass `-n auto`. Never start a detached process, and never use `&` or `nohup`.
- **Live pipeline runs are heavy.** Four coders share this machine. Add `--heavy-lock JNN` to every live-run wrapper call.
  - If the wrapper says the lock is unavailable, wait 60 s in the foreground and retry, for at most 15 minutes.
  - Run at most 4 live rows in total, one at a time.
  - Run a row with `cd <wt>/slim && python tests/set/run_set.py <key>` (it scores the row), or with the CLI for unscored rows.
  - Never kill python by name, and never use `taskkill /IM`.
- PathBank stays off for scored runs. Do not query the PathBank database.
- Suite: `tests/unit` must pass in full through the wrapper before you report.
- Commit on your branch only, with clear messages, and keep docs out of code commits where you can. Add an ERRORS.md entry for your change, using the next free A-number. Another job may take the same number; the orchestrator renumbers at merge. Do not push, do not merge, and do not rebase onto other job branches.

## Product owner standards
- "A fix that adds lots of wrong steps doesn't count as a win."
- Rulings of 2026-12-19 and 2026-12-20:
  - A quoted step from another organism needs confirmation in the target organism.
  - A KEGG reaction with no EC or KO goes solid only if it is on the organism's map, or if it is spontaneous with both sides on steps confirmed in the organism.
  - A step from another map comes in only if both its substrate and its product are already in the pathway and it passes the gene check. Keep it only if found goes up more than extras.
  - R02287 runs in the biosynthetic direction.
  - R00220 is always dashed.
  - Keep all database lookups.
- For every step your change makes solid across all 32 rows, judge it right, real but not in PathBank, or wrong, and give the source it rests on. Report found, extras and wrong for your change, measured by replay where possible and by live rows otherwise.

## Report back (at most 40 lines)
Include:
- your commit SHAs and the files you changed, with line counts;
- the suite result and the wrapper JSON paths, with 0 surviving processes;
- the replay or live numbers: found, extras, and wrong among the new extras;
- how those numbers compare with the estimate in your job section;
- any rule you could not meet, and any open question for the product owner.

Also write the full record to `C:/t/slimfetch/jNN/RESULT.md`.
