# Job 418: why the title molecule is not made. Count only, written 2026-12-31 before any count
Judged by `docs/output_quality/evidence/2026-12-31/STANDARD.md` (precision first, connectivity, gap measure; coverage reported only). Read it first.
Measure only: saved files, no model call, no change to any tree, no commit, no network. KEGG: cached answers only.
Why now: job 416 (C:/t/slimfetch/j416/RESULT.md, pieces.py) found a solid step makes the title molecule in only 17 and 18 of the 30 standard rows. Reuse its loading code and its title-molecule rule (`_Text.targets` in `out/describe_terms.py`).

## Runs
`C:/t/r4/out/gemma@o1` and `gemma@o2`, the 30 standard rows, code 123287ad. Every figure on both runs, and say how many runs it rests on. Answer key for the 25 KEGG rows: `C:/t/r4/kgold.json`; the row list and names: `C:/t/r4/well.txt` plus 401 403 408 411 412 (`C:/t/r4/set.txt`).

## Count
For each row where no solid step makes a title molecule, the cause, the first of these that applies, from the run's own files:
a. **made by a dashed or faded step**: a possible or faded step outputs a title molecule; give that step's reason for staying dashed.
b. **a different form of it is made**: a solid step makes a compound with the same ChEBI conjugate acid/base group (job 411 group map, `C:/t/slimfetch/j411/`), a ChEBI parent or child (is_a, relation.tsv.gz there), or the same name after case, spacing and charge words are ignored.
c. **target names the wrong compound**: the title molecule the package resolved (its id and name) is not the end product of the key (KEGG rows: the last compound of the key's main chain) or of the row's pathway name; give both.
d. **the making step is missing**: no step at all in the run outputs a title molecule or the key's end product; give the key's last reaction and whether the run received a record of it (received.json) and why it was not used.
e. **not known**.
Then a per-row table for all 30 rows (title molecule id and name, made solid yes/no in o1 and o2, cause), totals by cause over both runs, and three examples per cause (row, compound, the note or record that shows the cause). No judgement of yours beyond these rules.
Also count rows where the title molecule is made solid but in a piece other than the main one.

## Marks (fixed now)
This job builds nothing. The cause with the most rows over both runs is the next build candidate if it covers at least 5 rows a run; under 3 rows a run for every cause means no build from this.

## Rules
`TMO=570 bash C:/t/slimfetch/run1.sh j418 C:/t/frz-e3dc <label> C:/t/slimfetch/j418/<script>.py`. No `&`, no `python -`, no heredoc into python, never read `.env`, in C:/t/r4/out only gemma@o1 and gemma@o2. Other coders work in C:/t/slimfetch/wt415, j415 and j417: do not touch them. Usage may run to 100%. Write counts into RESULT.md as each part finishes, not only at the end. A part a safety check stops stays stopped: log it and go on.
RESULT.md in C:/t/slimfetch/j418/. Reply in six lines at most.
