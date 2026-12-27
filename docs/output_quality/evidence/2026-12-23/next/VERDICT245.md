# Review of job 245: APPROVE WITH CONDITIONS. Marks: NOT met. Do not put the rule to Angad

Labels are AI-made and were saved (`LABELS.md`, 23:38) before the key, the report or the counts were opened. No model call, no live row, no KEGG.

## Marks
| mark | needed | found | met |
|---|---|---|---|
| decided steps | 40 | 9 of 11 (8 without the job 226 step) | no |
| right | 90% | 5 of 9 (4 of 8 without it) | no |
| right, neighbour from another source | 90% of at least 15 | the same 9 steps, 5 right | no |
| breaks closed to opened | 3 to 1 | 1.6 to 1 (job's), 1.8 to 1 (mine) | no |
By the brief too few decided steps means not decided, with no third test on saved rows. Four wrong of nine is also far from 90%.

## Labels against the key
| step | rule | mine | result | record |
|---|---|---|---|---|
| S01 | cytosol | peroxisome | wrong | UniProt Q99489, P14920; Reactome R-HSA-6810076 |
| S02 | left out of this copy: a job 226 row | | | |
| S03 | mitochondrion | mitochondrion | right | UniProt Q05763 (GO, IDA) |
| S04 | cytosol | cytosol | right | Reactome R-HSA-174401 |
| S05 | endoplasmic_reticulum | extracellular | wrong | UniProt P19835; Reactome R-HSA-192417 |
| S06 | cytosol | er_membrane | wrong | UniProt Q8LG50, Q8L7R3 |
| S07 | er_membrane | undecided | not counted | Reactome R-HSA-1483190 lists two places |
| S08 | er_membrane | er_membrane | right | UniProt Q15125; R-HSA-6807052 |
| S09 | er_membrane | undecided, leaning cytosol | not counted | UniProt Q9NRA0, Q9NYA1; R-HSA-428273 |
| S10 | plastid | cytosol | wrong | UniProt Q9M9P3, P57751 |
| S11 | er_membrane | er_membrane | right | R-HSA-195690 |
S06 and S10 are my least certain: both enzymes also have a plastid form. Counting both as undecided gives 5 of 7.

## Breaks, my own way (`mybreaks.py`)
A pair is two solid steps sharing a main molecule. It is broken when their places differ, a part folded into its organelle, and no solid transport joins them.
| rule A | placed | pairs closed / opened | rows with fewer / more pieces |
|---|---|---|---|
| open, 102 rows | 75 | 185 / 109 | 19 / 3 |
| plant, 100 rows | 10 | 27 / 9 | 4 / 1 |
| both | 85 | 212 / 118 | 23 / 4 |
| unused without job 226 | 11 | 23 / 12 | 4 / 0 |
- The job's 88 / 56 and 67 / 35 come out the same from its own measure. All pair or break counts fail 3 to 1.
- One other reading passes: rows that end in fewer pieces against more, 23 to 4. So the breaks do not settle the marks under every reading. The step count and labels do.
- None of the breaks opened under rule A lies between two known places. Each is a newly placed step beside one still unplaced. The report does not say this.
- Rule B, no enzyme condition: 450 / 125 over the 203 rows, 3.6 to 1. It was not labelled, so it proves nothing.

## Finding 1, serious: job 226 is in the pool, the counts and the sheet
`pool.py` has no rule for j226. 30 of the 86 "unused" rows are files under C:/t/fast/j226/new. Their names, paths and the build folder `new` are in pool.json,
log/inv.txt and log/ls.txt (with solid and unplaced counts). One, S02, was drawn: its pathway name is on the sheet and its path in steps.txt. I labelled it before I knew.
RESULT.md does not say so, and the brief's limits do not name j226. The unused column of every table includes these rows.
The 203-row counts do not. Without them the unused pool is 56 rows, 11 steps placed, breaks 14 / 11 by the job's measure. No mark changes.
Smallest fix: skip j226, read10 and new30 paths in pool.py, rerun, and delete the 30 rows from the lists.

## Hold rows
None in a count, a list I checked or the sheet: 0 of the 203 base rows used, 0 pool names equal to one of the 11 hold names. dev24_123 is left out of the open rows.
pool.py leaves out by folder id first, but parses other files before it tests the name. RESULT.md says so. log/inv.txt may hold hold-run paths, as it says; I did not print it.

## Method
- Unused: jobs 178 and 210 have the same 203 rows; 0 pool rows match one by name and organism.
- The rule is coded as the brief states it: solid step, no place, main molecule shared, neighbour placed from a record, all agree, own enzyme recorded there among two or more. One pass.
  "Joined" is any shared main molecule in any direction, as in job 210. A stated choice.
- Seed 245, two a row at most, list before labels by the script's order. File times cannot prove no earlier draw.
- Repo: no commit, 0 lines added or removed. 0 live requests in my recount, 0 surviving processes.

## Conditions
Fix finding 1 and say it in RESULT.md. Record the j226 exposure with job 244's, where job 226's blindness is judged.

## Not checked
The labels of job 178 and 210. The coder's unit test run. j226 files were not opened by me.
