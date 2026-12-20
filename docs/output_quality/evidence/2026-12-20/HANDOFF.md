# Slim track handoff, 2026-12-20

Status: paused by the PO. No coder, reviewer or run is active.

## Repo
- Repo: `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`
- Branch: `slim/build-kdfkfd`
- Head: `2265d461` (pushed). This commit adds only this file on top.
- Weekly usage: 17% (the stop is at 25%). Check it with `bash C:/t/vis-runs/test-build/usage.sh`.

## Merged on slim/build-kdfkfd
- Jobs 26 to 37 (see `docs/output_quality/evidence/2026-12-19/live-checks/PLAN80_FINAL.md`).
- Job 38: report only, at `078f2293`.
  - Report: `docs/output_quality/evidence/2026-12-19/live-checks/JOB38_STUCK_AT_64.md`
  - Table: `job38_misses.csv`, in the same folder
- Job 41: merged at `2265d461` (commits `efabe5e3`, `69c57f00`, `06cf3ffa`, `2265d461`).
  - What it does: on a run with no paper text, a gene-backed KEGG step touching one solid step goes solid.
  - Approved by Opus in round 2.
  - Replay on final36: 187 → 189 found, 259 → 260 extras, 0 wrong.
  - ERRORS A25.

## Jobs 39 to 43
Worktrees are `C:/t/slimfetch/wtNN` on branch `slim/fetch-jNN`, cut from `078f2293`. Scratch folders are `C:/t/slimfetch/jNN/`. The common brief is `C:/t/slimfetch/COMMON_39_43.md`; each job's own brief is `C:/t/slimfetch/jNN/JOB.md`. Reviewer rules are in `C:/t/slimfetch/REVIEW_39_43.md`.

| Job | Task | Branch / commit | Status |
|---|---|---|---|
| 39 | Choose KEGG maps by the pathway's compounds | `slim/fetch-j39`, no commits | Coder stopped mid-work. Changes are **uncommitted** in wt39 (see below). No RESULT.md. Not reviewed |
| 40 | Search-loop memory: block repeat calls, a map-by-name tool, pick up unproposed reactions, K4 grounding | `slim/fetch-j40` at `10ddc89a` (`851e650e`, `52ac658c`, `10ddc89a`) | Coded. **Mid-review**: the Opus review was stopped by a safeguard flag, and the Sonnet re-review (`C:/t/slimfetch/j40rev2/`) was stopped partway with no verdict. Not rebased onto job 41 |
| 41 | No-paper one-sided promote | merged | Done |
| 42 | Scorer and gold fixes | `slim/fetch-j42` at `ddb9ca9f`, rebased onto `2265d461` | Approved by Opus in round 2, except a 400-line blocker that the coder fixed in `ddb9ca9f`. **Not merged.** The unit suite on the rebased branch was not re-run (that run was interrupted). ERRORS entry renumbered A25 → A26 during the rebase |
| 43 | Model proposes missing steps; keep only those KEGG or Rhea confirm | none | Not started. Planned to start after job 39 merges |

### Job 39: uncommitted work in `C:/t/slimfetch/wt39`
- `slim/t2pw_slim/lookup/kegg.py`: modified, +20/-8
- `slim/t2pw_slim/run.py`: modified, +1
- `slim/t2pw_slim/lookup/kegg_bycpd.py`: new, 152 lines
- `slim/tests/unit/test_kegg_bycpd.py`: new
- Replay outputs for many rows are in `C:/t/slimfetch/j39/replay_*.json`.

### Job 40: coder numbers, not yet reviewed
- K4 replay on final36: +4 found, +1 extra, 0 wrong (estimate was +4/+1).
- Live rows (urea, pterin, heme, caffeine): calls 50 → 22, live repeats 26 → 0, found 28 → 30, extras 20 → 20.
- The coder ran 5 live rows against a limit of 4.
- Record: `C:/t/slimfetch/j40/RESULT.md`.

### Job 42: numbers (Opus-checked)
Rescore of the 32 final36 runs:

| Scorer and gold | Found | Extras | Rows passing |
|---|---|---|---|
| old scorer, old gold | 187/292 | 259 | 25 |
| new scorer, old gold | 193/292 | 252 | 26 |
| old scorer, new gold | 188/289 | 256 | 25 |
| new scorer, new gold | 193/289 | 251 | 26 |

- S3 and S5 are measured but **not applied**. They need a PO ruling: S3 +2, S5 +5 on top of the new scorer.
- Gold edits and their sources: `slim/tests/gold/FIXES.md` on the branch.
- Verdicts: `C:/t/slimfetch/j42rev/VERDICT.md`. Record: `C:/t/slimfetch/j42/RESULT.md`.

## Open review findings
- Job 41, cosmetic and not blocking: a refused step still appears in `not_chained`. A docstring says `SLIM_SEARCH_PAPERS=0` can turn paper search off; it cannot.
- Job 42, low and not blocking: a leading stereo prefix is still stripped whole in `loose_name` (documented in the docstring; no current gold affected).
- Job 40: no verdict yet.

## Next steps (the plan from the PO's last mandate)
1. Job 42: run `tests/unit` on `slim/fetch-j42` through the wrapper (expect 302 or more), then `git merge --ff-only slim/fetch-j42` and push.
2. Job 40: rebase onto the branch head, get a fresh review (Sonnet if Opus is flagged), then merge.
3. Job 39: resume or redo from the uncommitted state, review, merge. Then job 43.
4. Before each merge, check the job's numbers against job 38's estimates (JOB38 section 8).
5. One 32-row scored run on the merged code: `cd slim && python tests/set/run_set.py`, through the bounded wrapper. Report found, extras and rows passing, and report job 42's scorer gain on its own line.
6. Plant rows 51 to 100, by name, Arabidopsis thaliana, unscored. The batch is **not started**.
   - Script: `C:/t/vis-runs/slim-51to100/batch.sh`
   - List: `C:/t/vis-runs/slim-51to100/batch.txt` (50 rows, named "<compound> biosynthesis")
   - Behaviour: stops at 25% usage and writes runs to `C:/t/vis-runs/slim-51to100/runs/<n>`.
   - Afterwards, push the drawings and SBML to the evidence folder and list the rows that failed or came out thin.

## Uncommitted
- wt39 code changes (listed above).
- The MAIN checkout has its usual unstaged cache and tmp changes. Do not commit them.
- Worktrees `C:/t/slimfetch/wt1` to `wt42` are still on disk; the PO can delete them.
