# Job 448 RESULT, subset candidate 2, old-set pairs 21 and 22 (branch slim/fetch-j448f, ecfd9e2c = 448e + 441 part C)
Measurement only, no code change, no commit, no model call. g21 and g22 made 0 live calls (all 30 DONE lines `live 0/..`); f21 made 23, f22 made 25. Old 30 rows, hold rows not in the set. Row 401 fails in all four arms (old fault).

## Scoring (same pass, same answers)
Live fetch step first (scoreN_live.py, rows in rowsN_live/), then the cache-only scorer (scoreF.py, rows in rowsF/), f21, g21, f22, g22 in one run (score_O.sh, bounded_run). 0 KEGG requests missed in all four arms. kgold.json sha256 66f725c79acef97366cb5420c83653b4b05822408943b2201a7a174ad996cf2d. Cache listing hash (http folder, names and sizes) before 933acfa74002de99, after d3f22cc0ea772281 (other jobs add files; nothing was missed). Tools: pairscoreO.py, stepsO.py, bkO.py, recO.py, kdiff.py, j414/gap.py, r4/kscore.py, q.py.

## Marks (each pair on its own)
| | pair 21 (f21 / g21) | pair 22 (f22 / g22) |
|---|---|---|
| 1 backed / judgeable = share, unjudgeable beside | 254/305 = 83.3%, unjudgeable 41 (solid 346) / 254/305 = 83.3%, unjudgeable 35 (solid 340) | 259/301 = 86.0%, unjudgeable 39 (solid 340) / 260/302 = 86.1%, unjudgeable 42 (solid 344) |
| 1 backed count | 254 against 254 (0) | 259 against 260 (-1, a repeat, below) |
| 1 added step wrong by its record | none | none |
| 2 title molecule made | 16 and 16 | 16 and 16 |
| 2 pieces (29 rows with a description) | 64 and 64 | 60 and 60 |
| 3 largest gap / gaps over two (25 key rows) | 1 / 0 both sides | 1 / 0 both sides |
| Coverage (of 183) | f21 160, g21 155 (+5) | f22 160, g22 160 (0) |
All three marks pass on both pairs. Reading of mark 1 for pair 22: the one backed step not counted in f22 (507 r1, R07214) is present in f22 as r1 with the same KEGG id R07214 and RHEA:23640 under other compound names, so it is a naming repeat, not a loss.

## Mark 2: rows whose count moved
- 503 in pair 21: 4 pieces against 3. g21 main route is tyrosine, HPP, HGA (stops there); f21 main route runs GGPP, PDP, 2-methyl-6-phytyl-benzoquinol, gamma-tocopherol, alpha-tocopherol. The extra piece is the branch/place split of the tocopherol side (delta and beta tocopherol, place chloroplast inner membrane against plastid). No break; the main route is longer and reaches the product. 412: 3 against 4 (-1). Title molecule unchanged everywhere.
- Pair 22: no row moved.

## Step lists
### Pair 21: 6 solid only in f21 (0 backed), 0 only in g21
| row | step | record | label | job |
|---|---|---|---|---|
| 503 | r34 PDP + HGA to 2-methyl-6-phytylbenzoquinol (RHEA:37975, EC 2.5.1.115, ath AT2G18950) | dashed in g21 | right (key step R07500) | record changes, not shown which job (evidence is Rhea and KEGG ids with ath genes: 441 part C or 442) |
| 503 | r35 to DMPBQ-ol (RHEA:37979, EC 2.1.1.295), r36 gamma- to alpha-tocopherol (R07236, RHEA:24012), r38 to delta-tocopherol (R07503), r41 delta- to beta-tocopherol (R07504) | same | right (key steps; c "cannot") | same |
| 503 | r44 2-methyl-6-phytylquinol to delta-tocopherol (R07503) | same reaction as r38 | repeat | same |
Key steps newly found in f21: R07500, R07502, R07236, R07503, R07504 (all faded in g21). No key step lost. 503 r7 tyrosine to HPP is solid with KEGG R00734 in f21, as in g21 (no oxidase record, no loss).
### Pair 22: 1 solid only in f22 (0 backed), 5 only in g22 (1 backed)
| row | step | record | label |
|---|---|---|---|
| 503 | gained r35 IPP + FPP to GGPP (R02061, RHEA:17653, EC 2.5.1.29, ath AT1G49530) | real precursor, c cannot | real but another pathway (terpenoid backbone) |
| 503 | lost r3 GGPP to PDP (R02063) | f22 r3 has the same R02063 step, neighbour scope in the diff tool | repeat, not lost |
| 503 | lost r39 phytyl-P + NTP to PDP (Rhea 38099) | f22 r36 carries the same reaction as RHEA:49276 | repeat |
| 503 | lost r40 PDP to GGPP (RHEA:26229) | runs GGPP to PDP backwards | wrong direction, loss is good |
| 503 | lost r41 tyrosine + 2-OG to HPP (RHEA:15093) | f22 keeps r7 R00734 for the same reaction | repeat |
| 507 | lost r1 ACC oxidase R07214 (backed) | f22 r1 has R07214 and RHEA:23640 | repeat (renamed) |
No key step lost or gained in pair 22. Matched steps with changed records: 4 in each pair, all row 403 (malate to pyruvate, oxaloacetate to pyruvate, pyruvate + H2O2 to acetate), Reactome or KEGG ids swapped, both passing.

## Faults seen in earlier pairs, read here
503 r7 oxidase record (RHEA:61248): absent in f21 and f22. 403 r6 alanine DH, 411 r23, 504 title, 403 place cut: none present (403, 411, 504 equal between f and g in both pairs).
