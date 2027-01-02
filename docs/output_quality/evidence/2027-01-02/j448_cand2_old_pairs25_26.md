# Job 448 RESULT, candidate 2, old-set pairs 25 and 26 (branch slim/fetch-j448g, a7ee0073 = 448f + 438 + 439 + 449 + 442 part D)
Measurement only, no code change, no commit, no model call. g25 and g26 made 0 live calls (all 30 DONE lines `live 0/..`); f25 made 133, f26 136. Old 30 rows, hold rows not in the set. Row 401 fails in every arm (old fault). Same method as RESULT_subset2_old.md.

## Scoring (same pass, same answers)
Live fetch step first (scoreN_live.py, rows in rowsN_live/), then the cache-only scorer (scoreF.py, rows in rowsF/), f25, g25, f26, g26 in one run (score_P.sh, bounded_run). 0 KEGG requests missed in all four arms. kgold.json sha256 66f725c79acef97366cb5420c83653b4b05822408943b2201a7a174ad996cf2d. Cache listing hash (names and sizes) before 34bfb88d0b74bc4e, after 7a32485e8973ac00 (other jobs add files; nothing missed). Tools: pairscoreP.py, stepsP.py, bkP.py, recP.py, kdiff.py, j414/gap.py, r4/kscore.py, q.py, evN.py, j448rev/comp.py (run with wtj448g).

## Marks (each pair on its own)
| | pair 25 (f25 / g25) | pair 26 (f26 / g26) |
|---|---|---|
| 1 backed / judgeable = share, unjudgeable | 260/307 = 84.7%, unjudgeable 40 (solid 347) / 254/305 = 83.3%, unjudgeable 35 (solid 340) | 267/309 = 86.4%, unjudgeable 45 (solid 354) / 260/302 = 86.1%, unjudgeable 42 (solid 344) |
| 1 backed count | 260 against 254 (+6) | 267 against 260 (+7) |
| 1 added step wrong by its record | **one: 503 r44** | none |
| 1 backed steps lost | 3, all repeats or wrong-direction (below) | 3, same kind |
| 2 title molecule made | 16 and 16 | 16 and 16 |
| 2 pieces (29 rows) | 68 against 64 (+4) | 67 against 60 (+7) |
| 3 largest gap / gaps over two (25 key rows) | 1 / 0 both sides | 1 / 0 both sides |
| Coverage (of 183) | 170 against 155 (+15) | 173 against 160 (+13) |
By the letter: mark 1 fails on pair 25 (one added wrong-direction step), passes on pair 26; mark 2: no break by molecule on either pair (pieces are place splits and branches, ruled below) so pass, but the piece count is up +4 and +7; mark 3 passes on both.

## Mark 1: the added step wrong by its record (pair 25)
503 r44 PDP + NADP+ to geranylgeranyl diphosphate (RHEA:26229, EC 1.3.1.83, ath AT1G74470, uniprot note). The equation is the Rhea master orientation phytyl diphosphate + 3 NADP+ = GGPP + 3 NADPH, the opposite of the route (GGPP to PDP is f25 r3, RHEA:64380). Wrong direction. Scored backed-able (a, b pass, c cannot). In g25 it is absent; in f26 the same record is dashed (g26 has it solid, lost in f26, good).

## Mark 2: rows whose count moved (comp.py, compP.out)
- 503, 3 to 6 (pair 25) and 4 to 7 (pair 26). Main piece holds GGPP, PDP, HGA + PDP to MPBQ, delta- and beta-tocopherol and the tocotrienol starts (13 compounds at plastid). Separate pieces: gamma- to alpha-tocopherol at plastid against MPBQ to DMPBQ-ol at chloroplast inner membrane (place split of the main route: same molecules written in two places, no transport step), HGA at cytosol with HPP (place split, also in g), and two tocotrienol tail pieces (branch, place split). No break by molecule; the g main route stops at HGA, the f main route reaches alpha-tocopherol.
- 511, 3 to 6 in both pairs. The chain cholesterol (lumped R02724-like step), pregnenolone, 17alpha-hydroxypregnenolone (CYP17A1, EC 1.14.14.19), 17alpha-hydroxyprogesterone, 11-deoxycortisol, cortisol is continuous by molecule; pieces are place splits (mitochondrial inner membrane, ER, not stated) plus two branches: cortisol to cortisone (r4) and the 20alpha-hydroxycholesterol side route (20alpha-OH-cholesterol to 17alpha,20alpha-diOH-cholesterol to 17alpha-OH-pregnenolone). No break by molecule.
- 411, 3 to 2 (pair 25) and 2 to 3 (pair 26): pair 26 gains the glycerolipid branch (below). 412: -1 in pair 25. Title molecule unchanged on every row of both pairs.

## Step lists
### Pair 25: 23 solid only in f25 (8 backed), 17 only in g25 (3 backed)
| row | steps | record | label | job |
|---|---|---|---|---|
| 503 | r27, r28, r30, r31, r32 (PDP + HGA, MPBQ to DMPBQ-ol, gamma- to alpha-tocopherol, delta-tocopherol, beta-tocopherol); dashed in g25 | KEGG module M00112 notes, ath genes | right (key steps) | 438/439 (module notes) |
| 503 | r33 to r38 tocotrienol branch (R10708, R10710, R10624, R10491, R10623, R10492) | module M00112, ath genes AT2G18950, AT3G63410, AT4G32770, AT1G64970 | right by the database; organism weight unclear (no paper) | 438/439 |
| 503 | **r44 PDP to GGPP** | above | **wrong direction** | 442 Rhea pick; not proven |
| 503 | r45 phytyl-P + NTP to PDP (RHEA:38099) | real VTE6 step, no EC | right, not judged | search loop |
| 511 | r6 cholesterol to pregnenolone (lumped), r8 pregnenolone to 17alpha-OH-pregnenolone, r10 to 17alpha-OH-progesterone, r11 17alpha,20alpha-diOH-cholesterol to 17alpha-OH-pregnenolone (all backed) | hsa 1583, 1586, 3283 | right (human CYP17A1 route); r11 alternate side-chain route, real | search loop |
| 511 | r9 20alpha-OH-cholesterol to 17alpha,20alpha-diOH-cholesterol (c fails), r4 cortisol to cortisone (key M00109 step, c fails) | hsa 1586, 3290 | real, side branches; r4 right by the key, cortisol inactivation | 438/439 for r4 |
| 519 | r1 CO2 to formylmethanofuran, r17, r18 (R04541, R11931), r11 methane step (paper) | module M00567, mmg genes (backed) | right; r11 is the same reversed methane step g25 carries | 438/439 |
Lost in pair 25 (g25 only): 503 r7 and r32 tyrosine to HPP (paper + KEGG R00734, Rhea 15093); **503 r7 stays in f25 only as a dashed, paper-only neighbour step with no record: the right step is lost, recurrence of the earlier 503 r7 fault (as a loss, not the oxidase record)**; 503 r40 IPP + FPP to GGPP (real precursor, another pathway); 503 r45 to r47 GGPP to PDP in three steps (repeat of the lumped r3 kept in f25); 511 r2, r3, r4, r9 P450scc sub-steps (repeat, finer split); 519 r1, r14 (methane step in the wrong direction, f25 carries it as r11), r4 (wrong direction), r9, r11 (real, not backed); 411 r26 (CDP-choline + DAG to PC, b fails for ath: repeat of AAPT step f25 keeps) and r28 (PE-methylation, repeat). Backed lost, 3: 519 r1 (wrong direction), r4 (wrong direction), r14 (wrong direction), each with its forward step present. Coverage: no key step lost.
### Pair 26: 24 solid only in f26 (9 backed), 15 only in g26 (3 backed)
- Gained: 503 r28, r32 to r37 (tocotrienol branch and the tocopherol cyclase step), r42 IPP + FPP to GGPP (real, another pathway), r44 EPSP to chorismate (shikimate, another pathway), r46 VTE6 step; 511 r4 (cortisol to cortisone), r6, r7, r8, r10, r11 (CYP17A1 route, all right, 5 backed); 519 r2 H2 to formylmethanofuran (paper), r5 methane step (wrong direction, as g26 r1), r9, r11, r12 (module M00567, backed); 411 r18 glycerol-3-P + acyl-CoA to LPA, r20 acyl-CoA + LPC to PC (Lands cycle), r22 PA to DAG (ath genes, c fails): real but another pathway (glycerolipid and acyl editing). None has a failing part b.
- Lost: 503 r7 and r41 tyrosine to HPP (again, r7 dashed with no record in f26); 503 r3 and r39 (repeats, f26 holds them as R02063 and RHEA:49276 steps), r40 PDP to GGPP (wrong direction, loss good), r34 (gamma-tocopherol cyclase, f26 has r28); 507 r1 (repeat, renamed); 511 P450scc sub-steps (repeat); 519 r1, r4 (wrong direction), r2, r12 (real, not backed).

## Candidate 2 against candidate 1 (f25 against f21, f26 against f22; a cross-table, not a mark)
| | f25 / f21 | f26 / f22 |
|---|---|---|
| solid, backed, judgeable, unjudgeable | 347, 260, 307, 40 / 346, 254, 305, 41 | 354, 267, 309, 45 / 340, 259, 301, 39 |
| share | 84.7% / 83.3% | 86.4% / 86.0% |
| title molecule, pieces | 16 and 16; 68 / 64 | 16 and 16; 67 / 60 |
| gap, gaps over two | 1 / 0 both | 1 / 0 both |
| coverage | 170 / 160 | 173 / 160 |
| solid steps gained / lost (backed) | 18 (8) / 17 (3) | 23 (9) / 10 (2) |
What 438/439/449/442 D add: the tocopherol and tocotrienol module steps (key R07501, R10708, R10710, R10624, R10491, R10623, R10492 newly found), 511 cortisol to cortisone, the 519 module steps R03464, R04464 (and R03015, R04541 in pair 26); backed count +6 and +8; coverage +10 and +13. What they cost: the right step tyrosine to HPP (503 r7, solid with R00734 in f21 and f22) is a dashed, record-less neighbour step in f25 and f26 (r32 or r41 Rhea 15093 also gone); 503 r44 wrong direction in pair 25 only; the GGPP to PDP three-step and IPP + FPP to GGPP steps drop (repeats and a real precursor); +4 and +7 pieces (place splits and branches); unjudgeable +6 in pair 26. The oxidase record RHEA:61248 does not recur (442 part D).

## Earlier faults, do they recur?
- 503 r7: **recurs as a loss** in both pairs (dashed, no record); the oxidase record is gone.
- 403 r6 alanine DH (RHEA:18405): absent in f25 and f26 (403 holds only the beta-alanine step r9).
- 411 r23 CDP-choline hydrolysis (RHEA:32487): in f25 it is R09538 (same reaction) and `possible` (dashed), not solid; absent in f26.
- 504 title loss: absent; 504 title is "yes" in f25 and g25, "cannot tell" in f26 and g26, and the backwards R03816 step r18 is still solid in f25 and g25.
- 403 place cut: absent (403 has 2 and 2 pieces in pair 25, 3 and 3 in pair 26; acetyl-CoA to malonyl-CoA unplaced as in g).
