You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Common rules, slim jobs 56 and 57 (2026-12-21)

`MAIN/slim/jobs/COMMON_50_53.md` binds (and through it `COMMON_39_43.md`), with these changes:
- Base is `4ff14e45` (head of `slim/build-kdfkfd`, jobs 49a, 51-55 merged). Worktree `C:/t/slimfetch/wtNN`, branch
  `slim/fetch-jNN`, scratch `C:/t/slimfetch/jNN/`. Already created; do not create or remove worktrees.
- **Baseline is final55**: 205/289 found, 240 extras, 28 passing. Run folders are named in
  `C:/t/vis-runs/final55/final55.out` (under `MAIN/slim/runs/`). The 100 plant runs on the same code are in
  `C:/t/vis-runs/slim-1to100-v2/runs/<n>/` (names and organisms in `batch.txt` there). The 36 new pathways are in
  `C:/t/vis-runs/pb36/runs/<n>/` (only the finished ones).
- Two other batches are running from MAIN's checkout right now. **Do not run live rows** and never touch MAIN's
  checkout, `C:/t/vis-runs/` (read only) or the heavy lock. Replays on saved `pathway.json` files only.
- Only jobs 56 and 57 run; they touch different files.
- ERRORS.md rows: A39 for job 56, A40 for job 57. One docs-only commit each.
- Lines: `git diff --numstat 4ff14e45..HEAD`, `t2pw_slim/` and `tests/` separately.
- Tests run the real thing, no mocks or monkeypatch. `tests/unit` in full on the final code, through the bounded
  wrapper with `--cwd C:/t/slimfetch/wtNN/slim` and `--basetemp=C:/t/jNNbt`.
