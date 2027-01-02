# Job 437: missed key steps, new 30, gemma@w1 and gemma@w2 (count only)

## Answer
Small steps and whole stages are about half each by step count (19 small and 22 or 23 in whole stages), but the whole stages are only two rows of 30.
- w1 41 misses (171/212 found), w2 42 misses (170/212). Reproduced exactly with a copy of kscore426.py logic (miss437.py).
- Shape: small (1 or 2 in a row) 19 of 41 (w1), 19 of 42 (w2). Whole stage (3+ in a row) 22 (w1), 23 (w2). The whole-stage misses sit in only two rows:
  542 Avermectin (steps 1-16 of 16, both runs) and 543 Reductive acetyl-CoA (steps 1-6 of 7 in w1, 1-7 of 7 in w2).
- Cause: small misses are dashed (i): 18 of 19 (w1), 18 of 19 (w2); the other one is a KEGG record read with the R id but no step made (iii).
  Whole-stage misses are mostly read-but-not-made (iii, 17 of 22 w1, 19 of 23 w2, of which 16 are row 542) and no record names it (iv, 3 w1, 4 w2).
- Scorer miss (ii): 0 in both runs. No solid step under another id or name was found.
- So: we lose single steps by leaving them dashed (the KEGG record of the pathway lists them, or only the database backs them), and we lose two whole stages in two rows.
  Not-read is a minority (7 of 83 steps, all row 543).

## Method
miss437.py. Same found rule as kscore426 (copied, not changed). Shape: misses in order of the key's counted steps (gene not false); run of 1 = s, run of 2 = s2 (small, one neighbour also missed), run of 3 or more = w.
Branches inside a module are not encoded in the key, so "whole branch" is not counted apart.
Cause order: (i) a dashed reaction matches by id or by compound name (names from cached KEGG reaction and compound answers, cofactors ignored); (ii) a solid reaction matches by name only;
(iii-paper) both sides' names appear in one file under papers/; (iii-record) the R id or both names appear in received.json, search.json or agent.jsonl; (vi) solid step only in the opposite direction; (iv) else.
Cause (v) (not this pathway or organism) was not judged: the script cannot. Reads used only local files; the KEGG names came from the shared http cache, no request.

## Tables (clean 23 + repeat 7; repeat rows in brackets)
w1 (found 171/212)
| shape | i dashed | ii scorer | iii-paper | iii-record | iv | total |
|---|---|---|---|---|---|---|
| s (1) | 10 [1] | 0 | 0 | 1 | 0 | 11 |
| s2 (2) | 8 | 0 | 0 | 0 | 0 | 8 |
| w (3+) | 2 | 0 | 0 | 17 | 3 | 22 |
| all | 20 | 0 | 0 | 18 | 3 | 41 |

w2 (found 170/212)
| shape | i dashed | ii scorer | iii-paper | iii-record | iv | total |
|---|---|---|---|---|---|---|
| s (1) | 12 [2] | 0 | 0 | 1 [1] | 0 | 13 |
| s2 (2) | 6 | 0 | 0 | 0 | 0 | 6 |
| w (3+) | 0 | 0 | 2 | 17 | 4 | 23 |
| all | 18 | 0 | 2 | 18 | 4 | 42 |

Stages (runs of steps): w1 542 steps 1-16 of 16; 543 steps 1-6 of 7. w2 542 steps 1-16 of 16; 543 steps 1-7 of 7.
Repeat rows hold 1 miss (w1) and 3 (w2); the rest are in the clean 23.

## Why dashed (cause i), as the run wrote it
Of 20 (w1) and 18 (w2): 11 and 10 are "the KEGG record of this pathway lists it" (database backing only, not confirmed solid; 1 w2 is a name match only).
Most of the rest carry database evidence only (paper=False, db=True in the tsv detail), with the run's own reason text given there; 2 in w1 carry paper evidence only.
I did not re-judge why each was dashed; they are counted only.

## Whole stages
- 542 Avermectin: 27 to 32 reactions per run, all dashed (status abstract_only, publisher blocks both papers). No solid step, so all 16 key steps miss. The R ids of the key
  appear only in the KEGG map call output; no reaction the run made matches a key step by id or name. Cause as sorted: iii-record, but it is a KEGG listing of ids only, no paper text names them.
- 543 Reductive acetyl-CoA: w1 steps 3-5 (R00943, R01655, R01220) are not named by any paper or record; steps 1 and 6 dashed; step 2 R id seen only. w2: steps 1 and 7 both molecules in one paper but no step made; steps 3-5 none; step 6 one side in the paper.
  Name matching can fail on folate names, so steps 3-5 as (iv) rest on my normaliser.

## Full list
C:/t/slimfetch/j437/misses_w1.tsv and misses_w2.tsv (row, step, R id, compounds, shape, run length, cause, detail, clean or repeat). Log: miss.out. Names: names.json.

## Not done
- Cause (v) not judged. No step was read against a paper. The (iv) rows were not checked by eye.
- Repeat rows not run apart beyond the tag.
- No test of whether a paper that names both molecules states the step; iii-paper is name presence only.

## Suggests (no build)
Two whole stages (one row blocked by paywalled papers, one with few papers) and a dashed rule make up the loss; the single misses come from the dashed rule, not from reading.

## Scripts
names.py (cache names), miss437.py (count), probe542.py (row facts), cachescan.py, explore.py. All run through bounded_run.py; wrapper reports in wrap/.
