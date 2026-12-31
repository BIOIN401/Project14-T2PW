# Job 414: Qwen against Gemma on the standard set, and the obvious gaps, judged by the standard. Written 2026-12-31 before any scoring
The standard (Angad, 2026-12-31): `docs/output_quality/evidence/2026-12-31/STANDARD.md`. Read it first. Precision, connectivity and coverage are each pass or fail.
Measure only, saved files only. No model call, no change to any tree, no commit. KEGG: cached answers only (C:/t/slimfetch/COMMON_LOOP.md KEGG section); an uncached record is "cannot" and listed.

## Runs (all on the same package, merge 123287ad; frozen trees C:/t/frz-m123287 and C:/t/frz-e3dc hold it)
- Gemma: `C:/t/r4/out/gemma@o1`, `gemma@o2` (each its own empty model cache).
- Qwen (qwen/qwen4-35b-a3b answers every prompt but relevance and names, which Gemma answers): `C:/t/r4/out/qwen@std1`, `qwen2@std1` (separate Qwen caches).
- Rows: the 30 standard rows (`C:/t/r4/well.txt` plus 401 403 408 411 412). Costs: DONE lines in `C:/t/r4/log/<arm>_<row>.log`.
Job 413 already scored o1 and o2 with backed.py: `C:/t/slimfetch/j413/` (reuse its detail files and method; do not rescore them unless needed for a like-for-like count, and say so).

## Part 1, the model. Marks fixed now
| Mark | Qwen passes only if (two runs a side) |
|---|---|
| Precision | backed share (backed.py: solid steps passing a, b and c over solid steps) mean of Qwen runs not below mean of Gemma runs. List every solid step that fails in both Qwen runs and in neither Gemma run, with the part it fails |
| Connectivity | rows where the title molecule is made (summary.json / out.title) in both Gemma runs but in neither Qwen run: 0. Total pieces of the main route (summary.json) not up |
| Coverage | KEGG answer steps found (`C:/t/r4/kscore.py`): mean of Qwen runs at least the mean of Gemma runs, and neither Qwen run under 156 (the lowest of today's runs) |
Report beside the marks: cost per pathway (mean, and the most expensive row), failed runs, paper-backed steps, extra steps.

## Part 2, obvious gaps (round 4 track 3). Marks fixed now
In gemma@o1 and gemma@o2: KEGG answer steps of the 25 KEGG rows (`C:/t/r4/kgold.json`, gene of the species or no enzyme) that are absent from pathway.json (neither solid nor dashed), while a database record the run received holds that reaction (`received.json` rows of what "record" whose id is the step's KEGG reaction id, or a Rhea id of it, used false).
Count per general cause, from the run's own records and logs (why the record was not taken: received.json "why", evidence notes, stage). No judgement of yours.
Mark: a build is proposed only if one general cause covers at least 10 such steps in both runs, each step has a record of the species (KEGG gene of the organism for its EC, as backed.py part b), and the steps sit on the main route (between two compounds already in the pathway, or joining a piece to the title molecule). Otherwise track 3 closes with these numbers.

## Rules
`TMO=570 bash C:/t/slimfetch/run1.sh j414 C:/t/frz-e3dc <label> <script or backed.py args>`, split and resumable. No `&`, no `python -`, no heredoc into python, never read `.env`, no glob over C:/t/fast or C:/t/slimfetch beyond j413 and j414, and in C:/t/r4/out only the four arms above. Weekly usage: stop at 87%.
RESULT.md in C:/t/slimfetch/j414/: each mark pass or no with its numbers per run, per-row tables, the lists, commands. Say with every figure how many runs it rests on. Reply in six lines at most.
