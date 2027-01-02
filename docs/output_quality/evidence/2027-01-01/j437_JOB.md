# Job 437: the key steps we miss in the new 30. Small steps or whole stages, and why. Count only

You can do this well: each miss sorted by its real cause tells us whether we lose steps or whole parts of pathways.

Scratch `C:/t/slimfetch/j437/`. No worktree, no branch, no commit, no slim edit, no model call, no OpenRouter, no KEGG request (read only the
cached answer files named below).
Runs: `C:/t/r4/out/gemma@w1` and `gemma@w2` (new 30, rows 526..555; 7 repeat rows 526, 527, 529, 535, 537, 546, 554 apart from the clean 23).
Each run on its own. Key and scorer: job 426 (`C:/t/slimfetch/j426/kscore426.py`, key `C:/t/r4/kgold2.json`; README
`docs/output_quality/evidence/2026-12-31/standard/README.md` on branch slim/fetch-j426). Job 426 found 171 and 170 of 212.

## Count
1. Reproduce the found counts with kscore426.py (copy it; do not change its rule). List every missed key step per run.
2. Sort each miss by shape: (s) a small step (its neighbours in the key's order are found); (w) part of a whole stage (3 or more key steps in a
   row missed, or a whole branch). Give the stages as runs of steps.
3. Give each miss one cause, from the files: (i) in the file but dashed (status "possible"); (ii) in the file solid but under another compound id
   or name, so the scorer misses it (say which); (iii) a paper or record the run read names both molecules (search `papers/`, `received.json`,
   `search.json`, `agent.jsonl` text) but no step was made; (iv) no paper or record the run read names it; (v) the key step does not belong
   to this pathway or organism (a reading: AI-made, say so); (vi) other.
   Give causes per shape, per run.

## RESULT.md (write as you go)
Answer first: are the misses mostly small steps or whole stages, and mostly not read, read but not made, dashed, or a scorer miss. Then
tables, the full list of misses with shape and cause, what was not done. A count; say in one line what it suggests, without building.

## Limits
Scripts as files, run through `docs/pwml_recovery_sprint/evidence/bounded_run.py` (main checkout
`C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`) with `--cwd C:/t/slimfetch/j437`, a timeout, zero survivors. No `python -`, no heredoc into
python, no `&`. Never open `.env`. Plain short sentences, no em dashes, no quoted paper text.
