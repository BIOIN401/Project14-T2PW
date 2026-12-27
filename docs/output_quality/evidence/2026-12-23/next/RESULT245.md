# Job 245: may a step take its place from a neighbour that has one?

**Outcome: marks not met; not decided, and no third test on saved rows.**

Measurement. No code change, no commit, no model call, no KEGG, no live run. 1 live UniProt request, the rest from cache.
Counts are the job's; labels and the second break count are the reviewer's (AI-made, C:/t/slimfetch/j245rev/).

## Rows
- Used by 178 and 210 (both read the same set): 203 rows, listed in used.txt (103 open, one of them dev24_123 which is not opened here, and 100 plant).
- Unused pool: 56 saved rows (pool.json), newest saved file per requested pathway and organism. 45 have a solid step; 360 solid, 155 with no place.

## The rule, over all rows (cache only)
| | open (102) | plant (100) | unused (56) |
|---|---|---|---|
| solid steps with no place | 487 | 225 | 155 |
| of them: no neighbour with a place from a record | 228 | 155 | 111 |
| neighbours disagree | 110 | 35 | 25 |
| **B**: neighbours agree (no enzyme condition) | 149 | 35 | 19 |
| **A**: B and the own enzyme records it among several | 75 | 10 | 11 |
| B only, enzyme records no place | 30 | 16 | 3 |
| B only, enzyme records one place | 7 | 0 | 1 |
| B only, place not among the recorded | 37 | 9 | 4 |
| A, every neighbour from another source | 74 | 8 | 11 |
| A, a neighbour shares the source | 1 | 2 | 0 |

## Breaks between pieces by place (job 209's measure; 203 base rows start at 800, as in job 210)
"Entries" counts a break that only changed its sides as one closed and one opened. "By molecule" counts the change in breaks per row and molecule.

| rule, rows | steps placed | before -> after | entries closed / opened | by molecule closed / opened | rows with a new one |
|---|---|---|---|---|---|
| A, open | 75 | 548 -> 521 | 74 / 47 | 57 / 30 | 21 |
| A, plant | 10 | 252 -> 247 | 14 / 9 | 10 / 5 | 6 |
| **A, all 203** | 85 | 800 -> 768 | **88 / 56** | 67 / 35 | 27 |
| A, unused | 11 | 85 -> 82 | 14 / 11 | 10 / 7 | 7 |
| B, open | 149 | 548 -> 456 | 158 / 66 | 133 / 41 | 27 |
| B, plant | 35 | 252 -> 219 | 47 / 14 | 40 / 7 | 11 |
| B, all 203 | 184 | 800 -> 675 | 205 / 80 | 173 / 48 | 38 |
| B, unused | 19 | 85 -> 77 | 21 / 13 | 17 / 9 | 9 |

## Sample
11 placeable unused steps in 8 rows; 10 are on the list (at most two a row), seed 245. All 10 have every supplying neighbour from another source.
The list was drawn once from the first 86-row pool; S02 was then removed (see "Read and removed") and the other ids kept.
- steps.txt: the list. sheet.md: blind sheet (no neighbour, no place). key.txt, key.json: the rule's place, neighbours, sources, recorded places.

## Reviewer's labels and marks (AI-made, not ours)
The reviewer labelled 11 steps before opening the key. Without S02:
| step | rule | reviewer | result |
|---|---|---|---|
| S01 | cytosol | peroxisome | wrong |
| S03 | mitochondrion | mitochondrion | right |
| S04 | cytosol | cytosol | right |
| S05 | endoplasmic_reticulum | extracellular | wrong |
| S06 | cytosol | er_membrane | wrong |
| S07 | er_membrane | undecided | not counted |
| S08 | er_membrane | er_membrane | right |
| S09 | er_membrane | undecided | not counted |
| S10 | plastid | cytosol | wrong |
| S11 | er_membrane | er_membrane | right |

| mark | needed | found (reviewer) | met |
|---|---|---|---|
| decided steps | 40 | 8 | no |
| right | 90% | 4 of 8 | no |
| right, neighbour from another source | 90% of at least 15 | the same 8 steps, 4 right | no |
| breaks closed to opened, 203 rows | 3 to 1 | 1.6 to 1 (job's measure), 1.8 to 1 (reviewer's) | no |
The reviewer calls S06 and S10 the least certain; both as undecided would give 4 of 6.

## Reviewer's own break count (mybreaks.py)
A pair is two solid steps sharing a main molecule, broken when their places differ and no solid transport joins them.
| rule A | placed | pairs closed / opened | rows with fewer / more pieces |
|---|---|---|---|
| open, 102 rows | 75 | 185 / 109 | 19 / 3 |
| plant, 100 rows | 10 | 27 / 9 | 4 / 1 |
| both | 85 | 212 / 118 | 23 / 4 |
| unused, 56 rows | 11 | 23 / 12 | 4 / 0 |
- **One reading passes 3 to 1** (reviewer's): rows that end in fewer pieces against more, 23 to 4. So the breaks do not fail under every reading. The step count and labels do.
- **Reviewer's:** no break opened by rule A lies between two known places. Each is a newly placed step beside a step still without a place.
- Rule B over 203 rows: 450 / 125 pairs, 3.6 to 1. It was not labelled, so it proves nothing.

## Read and removed (job 226 should have been off limits; the brief did not say so)
- Read: pool.py and rule.py read whole pathway.json files of 30 j226 rows, computed places and breaks on them and put them in counts.
  ls.py printed their names, paths, folder (old or new) and solid and unplaced counts, and I saw that output. One step, S02, was drawn; I saw its pathway
  name, and the reviewer labelled it before knowing. inv.py read names and organisms of j226 and read10 files and listed them; I saw some read10 paths.
- Removed: those rows from pool.json, log/inv.txt (40 lines), log/ls.txt, steps.txt, sheet.md and the key; counts rerun without them.
- Kept: nothing from them in the lists or counts above. The reviewer's LABELS.md and VERDICT.md still name S02. The first report handed back gave counts that included them.
- pool.py now skips j226, read10, new30, any "hold" folder and hold run numbers by path, before opening a file.

## How the rule was read (choices the brief did not fix)
- "Place from a record": paper quote (not inferred), Reactome, Plant Reactome, UniProt. Places spread from neighbours are not used. One pass.
- Neighbour: solid step sharing a main, non-currency molecule, any direction (job 210's definition). A part and its organelle agree.
- Recorded places: db_place.record() of today's code, folded as job 210 folded them. "Among several" is two or more.
- "Shares a source": same paper, same Reactome database, or for UniProt a shared accession.

## Limits
- The pool is made of job runs of 12-21 to 12-26 from different code versions, some from branches not merged. No run was repeated.
- Pool rules (pool.py): leftover test, broken-lookup and copy folders, used row ids, and hold pathway names in any organism are left out;
  "2-methylbutanal" and "methylbutanal" count as one row.
- inv.py and the first pool.py runs parsed every saved pathway.json, hold-row runs among them. pool.py now skips hold rows by path first; 23 files with a hold pathway name and no telling path are still opened to read it. No step of a hold row
  was read, counted or placed. log/inv.txt may list paths of hold-named runs; do not use it for anything.
- A first try, inv.py, is superseded by pool.py.

## Checks
After the condition fixes: 56 unused rows, 11 steps placed, breaks 14 closed and 11 opened; key.json unchanged by the rerun. 0 UniProt lookups failed. tests/unit: 696 passed, 0 survivors.

## Scripts
pool.py, ls.py, rule.py, run.sh (bounded wrapper), cond.py and res.py (review conditions), fix.py (one-off edits), counts.json, holdnames.txt.
