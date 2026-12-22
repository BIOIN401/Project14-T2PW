You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Common rules, slim jobs 50 to 53 (2026-12-21)

Read `MAIN/slim/jobs/COMMON_39_43.md` first. It binds, with these changes:
- MAIN = `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`. Base is `cf662848` (head of `slim/build-kdfkfd`). Your worktree is `C:/t/slimfetch/wtNN`, branch `slim/fetch-jNN`, scratch `C:/t/slimfetch/jNN/`.
- **Baseline is final48**: 204/289 found, 238 extras, 28 rows passing. `MAIN/docs/output_quality/evidence/2026-12-20/final48/final48.out` names each run folder (saved `pathway.json`). The 100 plant runs are in `C:/t/vis-runs/slim-1to100/runs/<n>/`; names and organisms in `batch.txt` there (19 rows are not Arabidopsis; always use the row's own organism).
- What went wrong and why: `MAIN/docs/output_quality/evidence/2026-12-21/PLANT_FAILURES.md`.
- **`run.py` is at 400 lines. Do not touch it.** Stay inside your job's files. If you need another file, stop and report.
- Four coders run at once. Prefer replays. At most 3 live rows, one at a time, `--heavy-lock JNN`; if the lock is busy wait 60 s in the foreground and retry, for at most 60 minutes. Write live output under `C:/t/slimfetch/jNN/runs/`, never in `slim-1to100`.
- A fix that adds more wrong steps than it finds is not a win. Label every step your change adds, makes solid or demotes: right, real but not in PathBank, or wrong, with its source.
- KEGG writes many reactions without a true direction (salvage enzymes come out backwards). Never take KEGG's side order as proof of direction.
- No per-compound or per-pathway lists written to fit these rows. Rules must be general.
- `t2pw_slim/vendor/` may be edited inside slim; note each change in `vendor/__init__.py` (RULES.md).
- ERRORS.md: one docs-only commit, one row for your job with the table's real cell count (A34 for job 50, A35 job 51, A36 job 52, A37 job 53). Any fault you find outside your job: report it, do not fix it.
- `tests/unit` in full on your **final** code, after the last edit.
- Check `bash C:/t/vis-runs/test-build/usage.sh` before live rows. At 70% or more, stop and report.
- Do not push, merge or spawn agents. Report in at most 30 lines: commits, files with line counts, numbers, open questions. No quoted paper text. Full record in `C:/t/slimfetch/jNN/RESULT.md`.

## Product owner rule, 2026-12-21: general and small
- The code must be general. No pathway name, compound name, reaction id, EC number, gene id or PMID may be added to `t2pw_slim/` to make a row pass, in code, a list, a regex or a prompt. Tests may use real names as literal inputs.
- The code must stay small. Reuse what is there, delete what your change replaces, and prefer the shorter fix. If a fix needs many lines for a small gain, do not build it: report it.
- Report lines added and removed under `t2pw_slim/` and under `tests/` separately (`git diff --numstat cf662848..HEAD`).
