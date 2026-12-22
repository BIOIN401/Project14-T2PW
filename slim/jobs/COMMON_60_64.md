You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every little issue compounding in our code that everyone else has missed.

# Common rules, slim jobs 60 to 64 (2026-12-21)

The root `CLAUDE.md` of MAIN, `slim/RULES.md` and your agent file bind. MAIN = `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`.

**Goal.** A pathway name goes in; a model, SBML and drawing come out that match PathBank on about 80% of its steps. Judge every change by whether it finds more real steps without adding wrong ones. No row-specific code to move a number.

- Base: `1134335a` (`slim/build-kdfkfd` with jobs 58 and 59). Worktree `C:/t/slimfetch/wtNN`, branch `slim/fetch-jNN`, scratch `C:/t/slimfetch/jNN/`. All exist. Do not create or remove worktrees.
- **Baselines on the base code** (read only), being written now by the main session, in this order: `C:/t/fast/m58/fast/runs/<key>` (12 rows), `C:/t/fast/m58/pb36/runs/<1..36>`, `C:/t/fast/m58/set32/runs/s_<key>`. A row is finished when its folder holds `pathway.json`; `m58/run.out` is the log. Do not wait in a loop for a row: start with what is there, and use the older runs below meanwhile.
- Older runs, code ce01af6b (before jobs 56 to 59): `C:/t/vis-runs/pb36/runs/<n>/`, `C:/t/vis-runs/slim-1to100-v2/runs/<n>/` (plants; names and organisms in `batch.txt` there), and the 32 scored rows named in `C:/t/vis-runs/final55/final55.out`.
- Hold rows are 19, 20, 22, 24, 25, 28, 29, 31, 33, 36. Never open or list their steps. Totals only.
- **You run no live rows.** Prove your change by replay on saved `pathway.json` files. When your branch is ready, say in your report which batches the main session should run on it. One heavy Python job at a time per agent.
- Scoring: `C:/t/fast/pbscore.py <runs dir> C:/t/fast/pb36_map.csv [--hold]` and `C:/t/fast/fastscore.py <W> [<base W>]`; the scorer itself is `slim/tests/set/score.py`. PathBank gold is cached in `C:/t/fast/pbgold/`. Do not query the database.
- Job 58's replay tool is `C:/t/slimfetch/j58/replay.py`: copy it, do not edit it.
- Unit tests, wrapper command: see "Commands" in MAIN's `CLAUDE.md`, with `WT=C:/t/slimfetch/wtNN` and `--basetemp=C:/t/jNN/pt` (create `C:/t/jNN` first).
- `slim/ERRORS.md` row numbers: job 60 A43, job 61 A44, job 62 A45, job 64 A46. Docs-only commit, apart from code.
- Do not push, merge or spawn agents.
