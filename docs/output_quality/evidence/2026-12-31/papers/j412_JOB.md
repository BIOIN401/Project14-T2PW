# Job 412: the paper checker. Score full text by the row's database steps, the model judges only the best paragraphs. Written 2026-12-31 before any run
Angad said yes (2026-12-31, by relay) to building it on its own branch, unmerged, checked before any full run.
Question (NOW: why are reactions not extracted): the 30 standard rows found 2,028 papers and read 59, 33 of them abstract only; 23 of 159 found KEGG steps are backed by a paper.
Saved case: gemma@std1 row 503 Tocopherol (Arabidopsis), 4 of 13 KEGG steps, 0 by a paper, 4 papers read, all abstract only.
Worktree `C:/t/slimfetch/wt412`, branch `slim/fetch-j412` (from slim/loop a6dd053f). Scratch `C:/t/slimfetch/j412/`.

## Read first
`slim/RULES.md`; `docs/output_quality/evidence/2026-12-31/papers/j410_RESULT.md` and `j410_VERDICT.md` (the counts this rests on); job 410's scripts in `C:/t/slimfetch/j410/` (its C query form and Europe PMC answers, cached).
Code: `inputs/name_search.py` (search_by_name: the database frame comes first, then papers), `inputs/search.py` (find_papers, judge, rank_key, europepmc), the full-text fetchers (`inputs/pubmed.py`, `inputs/oa_pdf.py`, `inputs/pdf.py`), `out/received.py`, `run.py` stage_papers, `llm/prompts/relevance.txt`.
Refused before, do not rebuild: more than 3 papers (job 286); a pathway-name search in full text (LEDGER F28); relevance "about" and the name searched by its words (job 401); new search words for the pathway (A217).

## Build (one commit, then review fixes as separate commits)
1. **Candidates**: today's, plus those today's relevance call never judged (judge them too, as job 410 A did, but only the best `MAX_JUDGED`-ranked ones beyond today's cap: say how many), plus a Europe PMC body search by step: for each database step of the frame (at most 25, reaction order), `(BODY:"<left>" AND BODY:"<right>") AND OPEN_ACCESS:y`, and `BODY:"<enzyme>" AND BODY:"<right>" AND OPEN_ACCESS:y` when it names an enzyme, pageSize 25, the exact form job 410 used so its cache serves. Never the pathway name. The reaction index (job 411) is added only if the main session says it passed.
2. **Full text first**: fetch full text (the package's own fetchers) for at most `FETCH_CAP = 12` candidates per run, chosen by the number of different database steps they are known to touch (body hits, then abstract), relevance passes first.
3. **Plain score**: split each full text into paragraphs. A paragraph touches a database step when it holds a left and a right main molecule of that step, by any name the frame's compound record holds, whole words, case ignored. Paper score = number of **different steps** touched in any paragraph, never the number of hits, so a common molecule cannot carry a paper. No word lists, no names in code.
4. **The model judges only the best paragraphs**: for the top 6 papers by plain score, at most 4 paragraphs each (most steps first), one call per paper, a new prompt `llm/prompts/paragraph.txt`: for each numbered step, does this text state that conversion (yes/no, and the paragraph number). Strict JSON, read with the package's own parsing. A paper's checked score = steps the model says it states.
5. **Pick 3**: the row's species named first (organism score as today), then checked score, then plain score. The limit of 3 stays. A paper with no full text, or no step stated, falls back to today's order (abstract-only papers keep today's rank). Keep the accepted paragraphs and their steps on the paper so the run's quote check can use them.
6. **Record** in received.json: every fetch (used or not, why), every paper scored, its plain and checked score, which steps the model accepted, fetches not made because of the cap.
Size: about 200 lines in `t2pw_slim/` at most, one new module (suggested `inputs/check.py`) and the prompt. No file over 400 lines. Unit tests on literal input for the paragraph split and the step-touch count. No mocks.

## Step 3 check, before any full run (marks fixed now)
On the 30 standard rows (`C:/t/r4/well.txt` plus 401 403 408 411 412), using each row's saved frame and candidates from `C:/t/r4/out/gemma@std1/runs/<row>/` and live (cached) Europe PMC: run the checker's choice only, no extraction. Write per row: its 3 papers against today's 3 (received.json "read"), full text or not, plain and checked scores.
Write every accepted (paper, paragraph, step) to `C:/t/slimfetch/j412/accepted.jsonl`, with the paragraph text in `C:/t/slimfetch/j412/data/` (scratch, never the repo). Draw 40 at random, seed 412, into `sample40.jsonl` for the reviewer.
| Mark | Pass |
|---|---|
| S1 the reviewer reads the 40: the paragraph states the step it was accepted for | at least 32 of 40 (80%) |
| S2 rows whose 3 papers include at least one full text that states a database step | more than today's (count today's from received.json and the read papers' text_source) |
| S3 fetch cap and money | no row over 12 fetches; the check costs under $0.40 |
If S1 fails, stop: no full run. Report.

## Step 4, only if step 3 passes and the main session says go (marks fixed now)
Today's code (slim/loop) against this branch, frozen trees, 30 standard rows, **two runs a side, each run with its own empty model-reply cache** (play.py shares Gemma's replies across arms; a shared cache makes the runs copies, not repeats). Then the 16 obscure rows (`C:/t/r4/set.txt`), reported apart.
Marks: (M1) confirmed steps backed by a paper, per `slim/tests/set/backed.py`, mean of the two new runs minus mean of the two old runs, above the larger of 5 and the gap between the two old runs; (M2) the share of solid steps that hold up (backed.py) does not fall by more than 3 points; (M3) right steps lost are counted and listed by row. Stay inside the round's money; if two runs a side do not fit, use fewer rows and name them.

## Rules
Bounded only: `TMO=570 bash C:/t/slimfetch/run1.sh j412 C:/t/slimfetch/wt412 <label> <script>`; unit tests as in CLAUDE.md with WT=C:/t/slimfetch/wt412, temp under C:/t/slimfetch/j412/. No `&`, no `python -`, no heredoc into python, never read `.env`, no glob over C:/t/fast or C:/t/slimfetch beyond j410, j411, j412 and C:/t/r4/out/gemma@std1/runs. No KEGG call beyond the cache.
Commits: files by name, end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. No push, no merge. Weekly usage: stop at 88%. A part a safety check stops stays stopped: log it in RESULT.md and go on.
RESULT.md in C:/t/slimfetch/j412/: lines added and removed (`t2pw_slim/`, `tests/` apart), unit test count, the step 3 table and S2, S3. Reply in six lines at most.
