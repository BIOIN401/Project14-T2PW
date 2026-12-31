# Job 416: why the pathway arrives in pieces. Count only, written 2026-12-31 before any count
Angad, 2026-12-31: "what matters more is having a proper pathway where some steps may be merged but it's a clean and intelligible pathway".
Judged by `docs/output_quality/evidence/2026-12-31/STANDARD.md` as corrected: connectivity is the mark here, precision may not fall, coverage is reported, a merged (lumped) step counts as the step. Read it first.
Measure only: saved files, no model call, no change to any tree, no commit. KEGG: cached answers only.
Why now: job 414 (C:/t/slimfetch/j414/RESULT.md) found the 30 standard rows in 37 to 41 pieces per run.

## Runs
`C:/t/r4/out/gemma@o1` and `gemma@o2` (today's code, merge 123287ad, each its own model cache), the 30 standard rows (`C:/t/r4/well.txt` plus 401 403 408 411 412). Every figure on both runs, and say how many runs it rests on.
Read how the package itself counts pieces and the main route (`run.py`, `out/` modules that write summary.json "pieces" and the main route; ERRORS rows A225, A227, A230 for known causes) and use its definition, not a new one. Write the definition in RESULT.md.

## Count
1. Per row: pieces; solid steps per piece; main (not side) compounds of the pathway that are in no solid step at all; main compounds outside the piece that holds the title molecule (or the largest piece if no title molecule is made).
2. For each piece that is not the main piece, the cause that keeps it apart, the first of these that applies, from the run's own files (pathway.json, received.json, agent.jsonl, notes.md, evidence notes):
   a. **one molecule, two entries**: a compound of the piece and one of the main piece share a ChEBI id, a KEGG id, an InChIKey, or a ChEBI conjugate acid/base group (job 411's group map, C:/t/slimfetch/j411/), or the same name after case and spacing are ignored;
   b. **no id**: the compound that would join it has no ChEBI and no KEGG id, so no record could match;
   c. **step dropped**: a model step the run dropped as malformed (received.json "model step" rows) names compounds of both pieces;
   d. **dashed or faded step**: a possible (dashed) or faded step of the run joins the two pieces; give the reason it was not made solid (its evidence note or check), grouped;
   e. **side-compound split**: the pieces touch only through a compound marked side (A227);
   f. **missing reaction**: on the 25 KEGG rows, the answer key (`C:/t/r4/kgold.json`) has steps joining the two pieces that the run lacks: give how many reactions the key needs (1, 2, 3 or more, as the gap measure counts);
   g. **not about the pathway**: the piece holds no compound of the key or of the KEGG module/map of the row;
   h. **not known**.
3. Totals by cause over both runs, per row table, and the five biggest single examples for the top two causes (row, piece, compounds, the record or note that shows the cause). No judgement of yours beyond these rules.

## Rules
`TMO=570 bash C:/t/slimfetch/run1.sh j416 C:/t/frz-e3dc <label> C:/t/slimfetch/j416/<script>.py`. No `&`, no `python -`, no heredoc into python, never read `.env`, no glob over C:/t/fast or C:/t/slimfetch beyond j411, j414, j416, and in C:/t/r4/out only gemma@o1 and gemma@o2. Another coder is working in C:/t/slimfetch/wt415 and j415: do not touch them. Weekly usage: stop at 87%. A part a safety check stops stays stopped: log it and go on.
RESULT.md in C:/t/slimfetch/j416/. Reply in six lines at most.
