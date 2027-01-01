# Verdict, job 426 (second standard 30: list and answer key)

REJECT

Question 1 passes. Question 2 fails: 7 of 30 rows repeat a pathway already used, in the same organism.

## Question 1: was the key built before any run? PASS
- `C:/t/r4/kgold2.json` last written 2026-12-31 23:19:02 CST. `C:/t/r4/std2.txt` (the list it reads) 23:19:01.
- Commit de175b08 (list plus key) 23:19:26. cf906063 (23:20:04) touches only README.md, 2 lines.
- First run of rows 526 to 555: `gemma@w1_527.json` started_at 05:20:12 UTC (23:20:12 CST), 526 at 23:20:13. No other label in `C:/t/r4/log` ran these rows.
- Key on the branch equals kgold2.json apart from line endings (LF on the branch, CRLF on disk): `diff --strip-trailing-cr` is empty.
- Only de175b08 touches the key file on the branch. No entry changed after the first run.
- The key was built twice. The 23:17 build (`kg2.out`) had row 546 as Lycopene (E. coli, 0 of 12 steps with a gene). It was swapped for UDP-GlcNAc and rebuilt (`kg2b.out`, 23:19) before any run. The README says so.

## Question 2: does any row overlap an earlier set? FAIL
Method: names of every set read. Steps compared with `C:/t/slimfetch/j426rev/scan.py` (key2 main pairs against KEGG C ids in `C:/t/fast/pbgold` for pb36, dev24, fresh24, in tests/gold, and in the first 30's key; output `scan.out`, wrapper 0 survivors). C ids are missing in some PathBank steps, so I also checked enzyme names in PW002059 and PW002089.

Overlaps (same pathway, same organism):
| Row | Earlier set | Why |
|---|---|---|
| 529 Plastoquinone, A. thaliana | tests/gold PW012904 Plastoquinol-9 Biosynthesis, A. thaliana | 2 of 2 key steps are gold steps (HST, then the methyltransferase) |
| 535 Ceramide, H. sapiens | pb36 row 17 Sphingolipid Metabolism (PW000148); new30 h01 Synthesis of ceramides | 4 of 4 steps in PW000148; h01 is the same pathway by name |
| 554 Sphingosine, H. sapiens | pb36 row 17 (PW000148) | 5 of 5 steps. Its first 4 steps are all of row 535, a repeat inside the new set too |
| 537 KDO2-lipid A, E. coli | dev24 row 120 Lipopolysaccharide Biosynthesis III (PW002059) | All 10 Raetz enzymes (LpxA, C, D, H, B, K, KdtA twice, LpxL, LpxM) are named there |
| 546 UDP-GlcNAc, E. coli | dev24 row 114 O-Antigen Building Blocks (PW002089), dev24 row 120 | 4 of 4 steps (GlmS, GlmM, GlmU twice) in both |
| 527 Glucosinolate (Trp to glucobrassicin), A. thaliana | new30 p01 Glucosinolate biosynthesis (from aromatic amino acid) | new30 `p.md` lists the same chain to glucobrassicin |
| 526 Castasterone, A. thaliana | new30 p06 Brassinolide | new30 `p.md` chain runs campesterol to castasterone then brassinolide |

Near misses (other organism or a part only), not blocking:
- 553 Non-mevalonate, E. coli: new30 p08 MEP pathway, rice. Same pathway, plant not bacterium.
- 530 Flavanone, A. thaliana: 3 of 5 steps (PAL, C4H, 4CL) are steps of first-30 row 502 Monolignol, A. thaliana.
- 543 Reductive acetyl-CoA: 4 of 7 steps in gold PW000024 Folate Metabolism (human one-carbon steps).
- 538 Polyamine, E. coli: 2 of 4 in pb36 row 11 and gold PW000037 (human).
- 536 PLP, 534 Cholecalciferol, 533, 545, 547: 1 to 3 shared steps with central or human rows.
- Held-out rows (totals only): no name overlap; one held-out row holds all 4 steps of one new row.

## Cause and smallest fix
The README's method compares name words only and says new30 was not checked; tests/gold is not in its list. Fix: drop rows 526, 527, 529, 535, 537, 546, 554, or keep them marked as repeats and report the clean 23 apart.

## Only the product owner can decide
The set has already been run. Replacing rows now changes the set after results were seen. Scoring only the clean 23 avoids that.
