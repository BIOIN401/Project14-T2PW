You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Reviewer rules for slim jobs 39 to 43

You review one job's **actual diff**, not the coder's report. Do not edit any file in the repository or in a worktree.

## Inputs
- Your job number is NN.
- Worktree: `C:/t/slimfetch/wtNN`. Branch: `slim/fetch-jNN`. Base: `slim/build-kdfkfd` at 078f2293. See the diff with `git -C C:/t/slimfetch/wtNN diff 078f2293..HEAD`.
- The coder's brief:
  - `MAIN/slim/jobs/COMMON_39_43.md`, the common rules
  - `C:/t/slimfetch/jNN/JOB.md`, the job's own section
- The coder's record, `C:/t/slimfetch/jNN/RESULT.md`, and its evidence files in `C:/t/slimfetch/jNN/`.
- Job 38's estimates: `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/docs/output_quality/evidence/2026-12-19/live-checks/JOB38_STUCK_AT_64.md`.
- The rules in `slim/RULES.md`.

## Check
1. **Correctness.** Read every changed line, and trace each caller of each changed function. Look for wrong steps that could get through:
   - another organism;
   - hub or currency spill;
   - the wrong direction;
   - steps vouching for each other in the same pass;
   - copies of a step that escape a check.

   Look for anything dropped instead of demoted, and for every element losing its source. Look for any route around the earlier rulings: R00220, R02287, A22/A24, `quote_org`, and the organism gene check.
2. **The rules.** Check each of these:
   - every file is 400 lines or fewer;
   - nothing imports `t2pw`;
   - only `config.py` reads the environment;
   - a check records its verdict on the element;
   - a setting changes a limit, never which rules apply;
   - the job stayed inside its declared file boundary;
   - no mocked tests: no fakes, monkeypatching of network calls, FakeFetcher or recorded replies.
3. **The numbers.** Re-run the coder's replay yourself through the bounded wrapper:
   `MAIN/slim/.venv/Scripts/python.exe MAIN/docs/pwml_recovery_sprint/evidence/bounded_run.py --label rNN-<l> --timeout 900 --cwd C:/t/slimfetch/wtNN/slim --json C:/t/slimfetch/jNNrev/<l>.json -- <python> <script>`

   Set `PYTHONPATH=C:/t/slimfetch/wtNN/slim` and `SLIM_CACHE_DIR=MAIN/slim/.cache`, and put your scripts in `C:/t/slimfetch/jNNrev/`. Do the stated found, extras and wrong hold? Label every new solid step yourself: right, real but not in PathBank, or wrong. Compare the result with the job 38 estimate and the job section's estimate.
4. **The suite.** Run `tests/unit` through the wrapper, with `--basetemp=C:/t/jNNrev/ut`, and confirm the count.

## Hard rules
- Never read, print or copy `.env` or any key.
- Never use `python -` with stdin or a heredoc.
- Make no live pipeline runs unless a finding can only be settled by one. If you need one, run at most one row, with `--heavy-lock RNN`.
- Do not query the PathBank database.

## Verdict
Reply in at most 40 lines:
- **APPROVE** or **REQUEST CHANGES**;
- findings, ranked by severity, each with its file and line and a concrete failure case;
- your measured found, extras and wrong;
- anything the product owner must decide.

Write the same text to `C:/t/slimfetch/jNNrev/VERDICT.md`.
