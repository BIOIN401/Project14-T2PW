# Job 417: why compounds sit only in dashed steps, and what a species-listing rule would reach. Count only, written 2026-12-31 before any count
Angad, 2026-12-31: "What are these dashed pathway parts why can't we just add em into the solid". Judged by `docs/output_quality/evidence/2026-12-31/STANDARD.md` (precision first, connectivity, gap measure; coverage reported only). Read it first.
Measure only: saved files, no model call, no change to any tree, no commit, no network. KEGG: cached answers only.
Why now: job 416 (C:/t/slimfetch/j416/RESULT.md, pieces.py, pieces.json) found 435 of about 860 non-side compounds per run appear only in dashed (possible) or faded steps, and all 18 extra pieces are joined by a dashed step. Reuse its loading code and its definitions (solid, side, link molecules).

## Runs
`C:/t/r4/out/gemma@o1` and `gemma@o2`, the 30 standard rows, code 123287ad. Every figure on both runs, and say how many runs it rests on.

## Count
1. **Why each dashed step stayed dashed.** For every dashed or faded step that holds at least one compound that is in no solid step, take the reason from the run's own files (the step's status, scope, evidence note, check results in pathway.json, received.json, notes.md). Read how the package decides solid against possible (`slim/t2pw_slim/`, the check and status code; ERRORS rows on "possible" and "species") and write the rule in RESULT.md in five lines. Group the steps by reason, and give per group: steps, compounds reached only through them, rows.
2. **What a species-listing rule would reach.** Rule under test: a dashed step becomes solid when a curated database (KEGG, PathBank, Reactome, PlantCyc, MetaCyc) lists that same reaction as part of that pathway for that species. Find which records the runs already hold that list reactions per species and per pathway (for example a KEGG organism map such as `ath00592`, a PlantCyc species database, Reactome species events, PathBank species pathways). Write which sources exist in the saved data and which do not. Then count, per run: dashed steps the rule makes solid, compounds that leave "only dashed", extra pieces of job 416 it joins, and of the 18 job-416 joining steps how many it reaches.
   Count separately, and do not mix in: steps reached only by a reference (any-species) pathway listing, not a species one.
3. If a reason other than "no species record" covers more of the dashed-only compounds than the rule in 2 reaches, name it, give its count and five examples (row, step, compounds, the note that shows the reason), and propose the job for it in three lines.

## Marks (fixed now)
- Build the species-listing rule next if, averaged over the two runs, it makes solid at least 20% of the dashed steps counted in 1, or at least 10 of the 18 job-416 joining steps.
- "No" result: under 10% of those steps and under 6 of the 18. Then the job in part 3 goes next.
- Between: say so; the main session decides.

## Rules
`TMO=570 bash C:/t/slimfetch/run1.sh j417 C:/t/frz-e3dc <label> C:/t/slimfetch/j417/<script>.py`. No `&`, no `python -`, no heredoc into python, never read `.env`, in C:/t/r4/out only gemma@o1 and gemma@o2. Other coders work in C:/t/slimfetch/wt415, j415 and j418: do not touch them. Usage may run to 100%. Write counts into RESULT.md as each part finishes, not only at the end. A part a safety check stops stays stopped: log it and go on.
RESULT.md in C:/t/slimfetch/j417/. Reply in six lines at most.
