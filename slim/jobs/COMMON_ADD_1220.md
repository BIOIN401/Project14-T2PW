You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Addendum, 2026-12-20 evening (jobs 39 repair, 43 round 2, 44 to 47)

Read `MAIN/slim/jobs/COMMON_39_43.md` first. It still binds, with these changes.

## What changed
- Head of `slim/build-kdfkfd` is `754a8aa7`. It holds jobs 40, 41, 42 and the K4 copy fix (`3ba4ab5d`). Jobs 44 to 47 are cut from it.
- **Baseline is final43**, the 32-row scored run on that head: 200/289 found, 248 extras, 28 rows passing. Its table, per-row compare and run folders are in `MAIN/docs/output_quality/evidence/2026-12-20/final43/` (`final43.out`; each row's run folder is the `--out` path on its `>` line, under `MAIN/slim/runs/set-<key>-20261220-*`). Replay against those `pathway.json` files with the current scorer (`slim/tests/set/score.py`). Job 38's replay tools are in `C:/t/slimfetch/j38/` (copy, do not edit).
- PO rulings 2026-12-20: scorer changes S3 (reversed) and S5 (lumped) are rejected; reversed and lumped steps are pipeline bugs (ERRORS D8, D9). The 22-call search-loop budget stays. No urea map alias.
- **Up to six coders run at once.** Live runs still take `--heavy-lock JNN`. If the lock is busy, wait 60 s in the foreground and retry, for at most 60 minutes. At most 3 live rows per job, one at a time. Prefer offline replays over live rows.
- **`run.py` is at 396 lines.** Job 39 and job 43 each own one line there. Jobs 44 to 47 add no line to `run.py`: call your code from an existing stage function in your own files.
- **ERRORS.md**: update the Status column of your job's existing row (D8, D9, F2, F5) or add the one new row your brief names. The orchestrator renumbers or resolves conflicts at merge.
- Stay inside your declared files. If you need a file outside them, stop and report it as an open question instead.
- Weekly usage stop is 70% (`bash C:/t/vis-runs/test-build/usage.sh`). If it reads 70% or more, stop and report.

## The standard
A fix that adds more wrong steps than it finds is not a win. Label every step your change makes solid, demotes, adds or removes across the 32 rows: right, real but not in PathBank, or wrong, with its source. Report found, extras and wrong against final43.

## Report
At most 40 lines, per the common brief. Full record in `C:/t/slimfetch/jNN/RESULT.md`. No quotes from papers. Plain short sentences, no em dashes.
