# Job 436: what still has no place, and are the places we write right? Count only

You can do this well: a clear sort of causes tells us which place work is worth doing and which is closed.

Scratch `C:/t/slimfetch/j436/`. No worktree, no branch, no commit, no slim edit, no model call, no OpenRouter, no KEGG. Live UniProt REST and
QuickGO requests allowed, one at a time, at most 300 in all; stop on a refusal and say so.
Data: the merged code's outputs (rule B with its fix, slim/loop 97bb4f36), already written from the saved runs: `C:/t/slimfetch/j433/out/B2/<run>/<row>/`
for gemma@b1, b2 (old 30; row 401 listed, not counted), gemma@w1, w2 (new 30; 7 repeat rows 526, 527, 529, 535, 537, 546, 554 apart from the
clean 23). Each run on its own, never averaged. Code: `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim` (out/where.py is the rule).

## Read first
`docs/output_quality/evidence/2026-12-23/NOW.md` (the places rows, among them 60 (job 209) and 103 (job 245: neighbour places, closed, marks
not met)), `slim/ERRORS.md` row A205, `docs/output_quality/evidence/2027-01-01/j433_RESULT.md`. List in RESULT.md every place idea already
closed, so none is proposed again.

## Count
1. Solid core steps with no place, each given one cause from the file: (a) no enzyme; (b) enzyme with no UniProt id; (c) records name no place
   or only places slim does not know (`places.KNOWN`); (d) records name several places and none was chosen (job 190); (e) other (say what).
2. Link molecules of solid core steps written in "not stated" (after rule B), one cause each: (f) the step has no place and the molecule has
   no placed step anywhere; (g) the molecule is placed in two or more places; (h) the pointer was refused because the step's record names
   another place; (i) other.
Per run, with counts and shares.

## Check the places we do write
Draw 40 (seed 436) over all four runs from written (step, place) pairs of solid core steps, in proportion to where the place came from (paper,
Reactome record, UniProt, GO, neighbour rule, rule B pointer). For each, read the step's enzyme's UniProt entry for this organism (and QuickGO
if UniProt gives none) and label: agrees, a part or the whole of it, disagrees, cannot tell. AI-made labels: say so. Give agreement by source.

## RESULT.md (write as you go)
Answer first: the biggest cause of missing places, and how often the written places hold up by source. Then tables, the labelled list,
closed ideas, requests made, what was not done. Pass or fail does not apply (a count); say what it suggests, in one line, without building.

## Limits
Scripts as files, run through `docs/pwml_recovery_sprint/evidence/bounded_run.py` (main checkout) with `--cwd C:/t/slimfetch/j436`, a timeout,
zero survivors. No `python -`, no heredoc into python, no `&`. Never open `.env`. Plain short sentences, no em dashes.
