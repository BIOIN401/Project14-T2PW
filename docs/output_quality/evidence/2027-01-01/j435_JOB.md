# Job 435: can any source fill the breaks left by a dashed step? Count first; build only if the count is worth it

You can do this well: each break traced to the rule that dashed it tells us whether one last search could ever close it.

Scratch `C:/t/slimfetch/j435/`. No worktree, no branch, no commit, no slim edit, no model call, no OpenRouter. KEGG only from cached answers
(the shared http cache); no KEGG request (the machine-wide limit lives in `C:/t/slimfetch/COMMON_LOOP.md`, and this job does not need it). Live
Rhea and Reactome requests allowed, one at a time, at most 300; stop on a refusal and say so.

## Question
Under the merged rule B, the largest cause of breaks left is a dashed step that would join two pieces (b1/b2/w1/w2: 9/7/15/14), plus one
break with no step (w2 530). A dashed step stays dashed until a database backs it for the species (Angad ruling 2026-12-23, memory
"paper-only steps are dashed"). Job 434 (`C:/t/slimfetch/j434/RESULT.md`) showed search finds a paper naming both molecules for about half of
these breaks, but a paper alone does not make a step solid. Job 437 (`C:/t/slimfetch/j437/RESULT.md`) found 11 of 20 dashed key-step misses carry
"the KEGG record of this pathway lists it". So: for each break, what exactly dashed the joining step, and would any database answer close it
under today's rules without a wrong step?

## Data
Breaks and their joining steps: job 433 part 2 outputs `C:/t/slimfetch/j433/out/B2/<run>/<row>/` and its scripts (score433.py, count432.py).
Job 434 lists the 45 breaks and 32 molecule pairs (`C:/t/slimfetch/j434/set2_pairs.txt`). Each run apart, never averaged; new set clean 23
and 7 repeats apart.

## Count, per break
1. The joining dashed step(s) and the rule that made each one dashed: its status history, `scoped`, reason notes in pathway.json (`notes`,
   `why`, checks). Group by rule; give the code line of each rule (file and function).
2. For each: is there a database answer already in the file or the cache that matches the step (Rhea by compound pair, KEGG reaction by
   compound pair or EC in cache, Reactome event), and does it carry species evidence for this organism under today's backing rules
   (`out/backing.py`, `tests/set/backed.py`)? Ask Rhea and Reactome live where the cache has nothing.
3. Label each break: (A) closable by an answer today's rules accept for this species; (B) an answer exists but not for this species; (C) an
   answer exists but today's rules reject it for another reason (say which); (D) no database answer; (E) the step itself looks wrong or from
   another pathway (AI-made reading, say so). Also the w2 530 no-step break.

## Pass mark for a build (fixed now)
Build a final search after the last dashing rule only if (A) is at least 10 of the 46 breaks across the four runs, with (E) at 0 among them.
Else write RESULT.md and stop. If it passes, do NOT build: report the count and the fewest lines it would take and where; the main session
opens the build as its own job.

## RESULT.md (write as you go)
Answer first (how many breaks a source could close, by label), then the per-break table, the dashing rules with counts, requests made, what was
not done.

## Limits
Scripts as files, run through `docs/pwml_recovery_sprint/evidence/bounded_run.py` (main checkout
`C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`) with `--cwd C:/t/slimfetch/j435`, PYTHONPATH on the main checkout's slim, a timeout, zero
survivors. No `python -`, no heredoc into python, no `&`. Never open `.env`; settings by path only. No names or ids in any rule. Plain short
sentences, no em dashes, no quoted paper text.
