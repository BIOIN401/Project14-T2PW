# Job 423 RESULT (written as counts come)
Change: slim/t2pw_slim/lookup/kegg.py, +2 -2 in t2pw_slim, 0 in tests. File at 400 lines. Usage at start: 3%.
Unit tests: 805 passed (bounded, exit 0). Commit 0030cc2c, frozen tree C:/t/frz-0030c.

## Step 4. Job 417's "organism has no gene" count, recounted (saved o1, o2; cache only; c417.py, c417.out)
Job 417 group C ("a record exists, the organism has no gene"): 115 (o1) and 117 (o2) steps. Void as a "no gene" figure: its partial-EC steps were judged by EC only.
Steps in C with no complete EC: 11 (o1), 13 (o2). By the cached KEGG route reaction -> KO -> organism gene:
| | o1 | o2 |
|---|---|---|
| gene via KO | 1 (501 r47, R07887, K10526) | 0 |
| KO known, no gene of the organism | 4 | 4 |
| reaction has no KO | 1 | 1 |
| no organism code or no KEGG reaction id | 5 | 8 |
Corrected count of steps with a record and no gene: **114 (o1) and 117 (o2)**. Of these, 6 and 9 could not be tested for a gene at all (no KO and no complete EC, or no code or id), so a firm "no gene" holds for 108 and 108.
The 104 full-EC steps are unchanged (job 417 found no cached gene in 100 of 100 checked).
Job 417's other KO finds (515 R10478, R10480; 518 R11671, R11673) are map steps. The map rule tests genes by EC only and this change does not touch it.

## Noise reading (diff423.py, o1 against o2, saved runs)
Two equal runs differ by 50 steps solid only in o2 and 51 solid only in o1, in 22 of 30 rows. So the fix is read against its own base run (k1 vs o1, k2 vs o2, same model cache), row by row, with the live model calls of each rerun row stated.

## The saved case (row 501, k1 against o1)
r13 R07887 (M00113, EC 6.2.1.-): possible in o1 ("ath has no gene for it"), filled (solid) in k1, now also matched to RHEA:54888. r23 R07902 (EC 3.2.1.-) stays possible in both: R07902 lists no KO, so there is nothing to test. The solid step's evidence note names the module, reaction and partial EC, but not the KO gene that decided it (as for no-EC steps before this change).

## k1 against o1 (drift included; base rerun b1 pending)
diff423.py: 27 steps solid only in k1, 16 solid only in o1, 9 rows changed. Of the 27, 4 are module steps whose ECs are all partial, the case this change opens: 501 r13 R07887; 518 r3 R11665, r6 R11670, r8 R11672. The rest is read against b1 (same cache) before it is put on the fix.
Live model calls per k1 row (of all calls): 501 14, 502 20, 503 20, 504 23, 506 16, 411 14, 514 12, 520 14, 518 7, 521 4, 507 2; 0 or 1 in the other 19 rows.
k1 precision rows scored (j413/score.py, KEGG cache only): 30 rows, 0 KEGG requests missed.

## k2 against o2 (drift included)
diff423.py: 30 solid only in k2, 19 solid only in o2, 10 rows changed. The partial-EC module steps are the same four as in k1: 501 r5 R07887; 518 r3 R11665, r6 R11670, r8 R11672.
k2 precision rows scored: 30 rows; 518 and 519 each missed 1 uncached KEGG request (that part is "cannot", never backed).

## Step 2, clean pair 1: k1 against b1 (same model cache; b1 made 0 live model calls in all 30 rows)
diff423.py: **5 steps solid only in k1, 0 solid only in b1, 2 rows changed.**
| row | step | reaction | EC | how | label from the record |
|---|---|---|---|---|---|
| 501 | r13 | R07887, OPC-8:0 CoA ligase step, module M00113 | 6.2.1.- | this change: K10526, ath genes | right |
| 518 | r3 | R11665, module M00837 (prodigiosin) | 2.3.1.- | this change: KO gene in smw | right by the KEGG module record |
| 518 | r6 | R11670, O-methyltransferase step, M00837 | 2.1.1.- | this change | right by the KEGG module record |
| 518 | r8 | R11672, aminotransferase step, M00837 | 2.6.1.- | this change | right by the KEGG module record |
| 501 | r53 | R05759, jasmonate to methyl jasmonate (JMT) | 2.1.1.141 | knock-on: with r13 solid the search loop asked new questions (14 live calls in k1 row 501) and took it | real, but past the title product (module M00113 ends at jasmonic acid): "real but another pathway" unless the scorer's main set holds it |
b1 precision rows scored: 30 rows, 0 KEGG requests missed.

## Step 2, clean pair 2: k2 against b2 (b2 made 0 live model calls in all 30 rows)
diff423.py: **4 solid only in k2, 3 solid only in b2, 2 rows changed.** Up: 501 r5 R07887; 518 r3 R11665, r6 R11670, r8 R11672 (the same four as pair 1). Lost in k2: 501 R07890, R07894, R07898 (absent), and with them the split hydratase halves r36, r40, r42 (same R07889/R07893/R07897 key as the lumped steps r7, r10, r13, so the diff does not list them). All six are right: KEGG M00113 beta-oxidation sub-steps, ath genes.
Why: in b2 the search loop made 13 tool calls and proposed 14 steps (these six among them). In k2, with r5 solid, it made 6 calls, proposed 0 and stopped ("6 searches in a row added no step"). The fix does not remove the steps; it changes the loop's opening state, and from that state the loop ends early.
Reproduced: row 501 on the fix from fresh copies of o2's cache, k3 and k4: halves absent in both (3 of 3 with k2). From o1's cache (k1) they stay. Present in o1, o2, b1, k1, b2.

## Ortholog check from the cache (kocheck2.py, the pipeline's own ortho_steps, KEGG cache only)
smw M00837: R11665 True, R11670 True, R11672 True. ath M00113: R07887 True (K10526, AT1G20480), R07902 no KO listed.

## Step 3, marks (2 runs a side: base b1, b2 against fix k1, k2; agg423.py, j414/gap.py, r4/kscore.py; 0 survivors each)
| Mark | base b1, b2 | fix k1, k2 | Result |
|---|---|---|---|
| Precision: backed share | 74.7, 75.6 (mean 75.14); solid 340, 344; backed 254, 260 | 74.1, 74.6 (mean 74.34); solid 344, 342; backed 255, 255 | **no** (down 0.8) |
| Newly solid step wrong by its record | | none | pass |
| Connectivity: pieces | 39, 36 (mean 37.5) | 36, 35 (mean 35.5) | pass |
| Title molecule made in both base runs, neither fix run | | 0 rows (16 made in every run) | pass |
| Gap measure: largest gap; gaps over two | 1, 1; 0, 0 | 1, 1; 0, 0 | pass |
| Coverage (number only), found of 183 | 155, 160 | 159, 164 | +4 each pair |
Why precision falls, per row (backed from j413 rows):
- 518, both pairs: 3 more solid, 0 more backed. The three steps pass part a (record) and c (main set) and are "cannot" on part b: backed.py `species_part` tests the species gene by complete EC only ("no EC or species enzyme to test"). The KEGG module's ortholog record gives smw a gene for each (above). The scorer has the same EC-only gap this job fixes in the frame.
- 501 pair 1: +1 backed (R07887 step). k1 also has r53, methyl jasmonate (R05759), solid and failing part c: real, past the title product.
- 501 pair 2: -5 backed (+1 R07887, -6 split halves lost by the loop's early stop).
On the mark as fixed in JOB.md, the job fails precision. By the standard a job passes only if all three marks pass, so it is **not merged**. No pass mark or scorer was changed after the result.

## Cost and usage
Model cost of the 6 rerun arms (k1, k2, b1, b2, k3 and k4 row 501): see DONE lines, C:/t/r4/log/gemma@{k1,k2,b1,b2,k3,k4}_*.log. Usage reading: see end.
Total model cost of the rerun arms: $0.18. Weekly usage 3% at start and end.
