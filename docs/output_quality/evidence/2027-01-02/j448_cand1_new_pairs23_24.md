# Job 448 RESULT, candidate 1, new-set pairs 23 and 24 (branch slim/fetch-j448f, ecfd9e2c)
Measurement only, no code change, no commit, no model call. g23 and g24 made 0 live calls (all 30 DONE lines `live 0/..`); f23 made 15 (15 rows with a live call), f24 made 26 (21 rows). New set rows 526 to 555. Same method as RESULT_final_new.md.

## Scoring (same pass, same answers)
Live fetch step first (scoreN_live.py, rowsN_live/), then cache-only (scoreN.py, rows in rowsN/), f23, g23, f24, g24 in one run (score_Q.sh, bounded_run). 0 KEGG requests missed. kgold2.json sha256 707acd0f04f9c3cd283d543aadea8bca18ec0c9f3c90582c51a64af4ee4a143a. Cache listing hash before 7a32485e8973ac00, after 2fbdd1aa1fa5cbcd (other jobs add files; nothing missed).

## Marks (each pair on its own)
| | pair 23 (f23 / g23) | pair 24 (f24 / g24) |
|---|---|---|
| 1 backed / judgeable = share, unjudgeable | 203/248 = 81.9%, unjudgeable 30 (solid 278) / identical | 199/241 = 82.6%, unjudgeable 33 (solid 274) / 199/240 = 82.9%, unjudgeable 33 (solid 273) |
| 1 backed count | 203 = 203 | 199 = 199 |
| 1 added step wrong by its record | none | none (one added step, below) |
| 2 title molecule made | 15 and 15 | 16 and 16 |
| 2 pieces (30 rows) | 69 and 69 | 67 and 67 |
| 3 largest gap / gaps over two (30 key rows) | 4 / 1 both sides | 4 / 1 both sides |
| Coverage (of 212) | 171 = 171 | 170 = 170 |
All three marks pass on both pairs, because the fix arms equal the base arms: pair 23 has 0 solid steps different either way (stepsQ23.out, bkQ23.out: count 0 and 0), no key step changed (kdiff empty), no piece or title change. Pair 24 differs by one added solid step.
Gap note: the largest gap 4 and one gap over two are present in both f and g (the same as g15, g7; the earlier fix arms with 440 removed it, this candidate does not).

## The one difference (pair 24)
535 r23 sphingomyelin to N-acylsphingosine + phosphocholine (KEGG R02541, EC 3.1.4.12, hsa gene 339221): solid in f24, dashed in g24. Scorer part a passes, b passes, c fails (not on the main set). Label: real reaction, another pathway (sphingomyelin breakdown to ceramide; the row's own route is not this one), not wrong by its record, not backed. Job: not shown (the note is a KEGG reaction, no module or UniProt note).

## Earlier faults, read in f23 and f24
- 530 r9 demethylxanthohumol to xanthohumol: `possible`, paper only, in f23 and g23 (no Rhea record attached, no b fail). Absent from the solid list in pair 24 (row 530 does not carry it solid). Fault absent.
- 534 r11 cholesterol to 7-dehydrocholesterol (RHEA:23984): `possible` (r8) in f23 and g23, not solid. Absent. 534 title molecule "no" in all four arms.
- 543 r4 pyruvate to oxaloacetate (b fail): not in the f23 or f24 solid lists (no difference from g). 543 r37, r38, r42 reversed or degenerate corrinoid steps: absent; the reversed step is `possible` (r14, R08433) as in g23, the solid methyl-Co steps run in the route direction (543 r8 in f23 equals g23, r9 in f24 equals g24).
- 528 R12401 (avenastenone to delta7-avenasterol): solid with AraCyc and module note in f23, g23 (r50) and f24, g24 (r54). No demotion.
- 553 DXS R05636: solid in f23 and g23 (r28, found by the search loop). Present.
- 552 accession P39639: appears 4 times in pathway.json of all four arms (a UniProt id in the evidence and protein list of row 552, kanosamine, Bacillus subtilis). Identical in f and g, so not caused by this candidate. Title molecule 552 "no" in all four arms; I did not judge the accession itself (what it should be was not stated and was not read beyond its presence).
