You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Reviewer rules, slim jobs 50 to 53

`MAIN/slim/jobs/REVIEW_39_43.md` binds, with these changes: base `cf662848`, baseline final48 (204/289 found, 238 extras, 28 passing), coder briefs `MAIN/slim/jobs/COMMON_50_53.md` and `C:/t/slimfetch/jNN/JOB.md`. Judge the diff, not the coder's report.

**Two extra checks, required by the product owner. Report both in the verdict, each with its own line:**
1. **General.** Read every added line under `t2pw_slim/`, prompts included. Any pathway name, compound name, reaction id, EC number, gene id or PMID added to make a row pass is a REQUEST CHANGES. So is a rule whose conditions only fit the tested rows; test it on rows the coder did not name (all 32 scored and all 100 plant runs are saved). Ids already in the code before this job are not this job's fault; list any you notice.
2. **Small.** Give lines added and removed, `t2pw_slim/` and `tests/` separately. Say whether the same behaviour could be had with clearly less code, and what can be deleted. Code that is much larger than its gain is a REQUEST CHANGES.

Give separate verdicts per commit when a job has independent commits. No live runs unless one finding depends on it (at most one row). At most 35 lines, no quoted paper text; same text to `C:/t/slimfetch/jNNrev/VERDICT.md`.
