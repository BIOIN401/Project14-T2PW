# Outside review: how the 12 are drawn. Written 2026-12-29 before any pathway was looked at
Pool: the 217 saved open rows of `j264/rows.py` (no hold row, nothing of job 226). A row counts when its run holds at least one confirmed step and draws a page.
One row per pathway name and organism: the newest by file date.
Group: plant, animal, microbe (bacteria, archaea, fungi, protists), from the organism in the file.
Size by confirmed steps: thin 1 to 5, middle 6 to 14, big 15 and more.
Seed 20261229. One row is drawn from each of the 9 cells; then one more from each group, from what is left of any size. An empty cell is filled from the same group, any size.
No row is swapped because we like or dislike it. Swapped only when: a safety filter stops its reader (then it is left out, not replaced).

## Readers, written before any reading
Each pathway is read by two of four readers, every pair of readers shares two pathways:
A: P01 P02 P03 P07 P08 P09. B: P01 P04 P05 P07 P10 P11. C: P02 P04 P06 P08 P10 P12. D: P03 P05 P06 P09 P11 P12.
Stage 1: names and organisms only; the reader hands in what a proper account should hold. Stage 2: the files. No reader sees our numbers, notes, rules or another reader's words.

## Change, 2026-12-29, before any file was shown to a reader
Reader B was stopped by a safety filter in stage 1, after its database lookups and before it handed in any account. The notice names no pathway. So all six of B's are left out for every reader:
P01 P04 P05 P07 P10 P11. Not retried, not reworded, not given to another model. Left: P02 P03 P06 P08 P09 P12, each still with two readers (A C, A D, C D, A C, A D, C D).

## Second question, added 2026-12-29 at Angad's word, before any verdict was in
Each reader also answers: is it a proper synthesis of what is published, or must a researcher still put pieces together? Verdict: finished synthesis, partly, not a synthesis. C and D got it just after the files, A gets it with the files.
Not done in the compare step: whether the run held a source for a missing piece and did not use it. That is the stopped job 173 (reactions a search listed and the model ignored) and close to 154. Counted in its place: does our own file hold the missing piece, confirmed, dashed or dashed and not drawn.

## Second stop, 2026-12-29
Reader A was stopped by a safety filter in stage 2, after it had opened the first files of P02, P03, P08 and P09 and before any verdict. The notice names no pathway. By the same rule all four are left out for every reader. Not retried, not reworded, not given to another model, no new pathways drawn. Left: P06 and P12, both read by C and D.

## Third stop and end, 2026-12-29
Reader C was stopped by a safety filter in stage 2 while on P06 and P12, the last two. Both are left out, reader D was stopped by the main session, and the review ends with no verdict.
