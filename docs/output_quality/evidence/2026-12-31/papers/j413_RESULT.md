# Job 413 RESULT: step 4 of job 412, scored (measurement only, no tree changed, no commit, no model call)

## Verdict
- Standard 30 rows: M1 **pass** (+22.5 backed by a paper, threshold 5), M2 **no** (-4.53 points, limit -3; -4.13 with row 401 left out), M3 6 lost, 8 gained (lists below).
- Obscure 12 rows: M1 **no** (+5.0, needs more than 5), M2 **no** (-4.59; -3.98 without 401), M3 1 lost, 1 gained.
- Reading the share: new runs add about 30 solid steps per run on the standard rows (337/331 old, 367/360 new) while backed stays about equal (253/254 old, 266/253 new). The extra solid steps are mostly not backed.
- Covered (kscore): found 162, 156 (old) vs 158, 153 (new) of 183; by paper 26, 24 vs 41, 38; extra 96, 101 vs 115, 115. Full lines in kscore.out.

## How it was scored
- Scorer: `slim/tests/set/backed.py` of C:/t/frz-b058 (diff against C:/t/frz-e3dc: identical). Its `judge` is run by `C:/t/slimfetch/j413/score.py` on every row folder of each run (the 25 plant/other rows 501-525 and 401-413), one JSON per row in `rows/<run>/`. The script changes no tree.
- KEGG: cached answers only. The inner fetcher refuses any rest.kegg.jp request that is not in the cache (never stored as "no such entry"). Other hosts (Rhea) go live through the throttle, as the brief allows.
- An uncached KEGG answer makes the part "cannot": gene list of one step -> part b of that step; the compound list of a map or module -> part c of the whole row (the script wraps `reference` and `species_part` of backed.py for this, in the scratch script only). Cannot is never backed.
- backed = a, b and c pass. Backed by a paper = backed and the step in pathway.json has evidence of kind "paper". Share = backed / solid. A run with no pathway or a failed run counts 0 for the row.
- Step identity for M3: same normalised main compounds on the same sides, or the same KEGG/Rhea id the step passed a with. A step backed only by a paper quote (no record) is matched across runs by names only, so the M3 lists are lower bounds in both directions (see 507 below).
- Scripts: score.py, agg.py (all tables: agg.out), lost_chk.py (lost_chk.out). Commands: `TMO=570 bash C:/t/slimfetch/run1.sh j413 C:/t/frz-b058 s_<run> C:/t/slimfetch/j413/score.py gemma@<run>` for o1 o2 n1 n2, then `... agg C:/t/slimfetch/j413/agg.py`, `... lost C:/t/slimfetch/j413/lost_chk.py`, `... ks C:/t/r4/kscore.py gemma@o1 gemma@o2 gemma@n1 gemma@n2`. All through the wrapper, 0 survivors. Usage 82% at start and end.

## Cannot (uncached KEGG), per run
### cannot counts per run (uncached KEGG answer)
- gemma@o1: whole rows unscored []; steps with b cannot for an uncached gene list: 0; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 88 of 389; rows with no finished run: []
- gemma@o2: whole rows unscored []; steps with b cannot for an uncached gene list: 1; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 81 of 380; rows with no finished run: []
- gemma@n1: whole rows unscored []; steps with b cannot for an uncached gene list: 2; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 95 of 426; rows with no finished run: []
- gemma@n2: whole rows unscored []; steps with b cannot for an uncached gene list: 5; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 86 of 414; rows with no finished run: []
Uncached KEGG requests, distinct:
- https://rest.kegg.jp/link/afv/ec:1.2.1.105
- https://rest.kegg.jp/link/ath/ec:2.3.1.156
- https://rest.kegg.jp/link/compound/map00785
- https://rest.kegg.jp/link/compound/md:M00089
- https://rest.kegg.jp/link/compound/md:M00552
- https://rest.kegg.jp/link/hsa/ec:2.7.1.111
- https://rest.kegg.jp/link/mmg/ec:2.3.1.111
- https://rest.kegg.jp/link/rn/cpd:C01506+cpd:C15588
================ CLEANUP REPORT ================
report schema version   : 1
wrapper build           : sha256:83d139543d4c01b33984b6ca9fb0943db461d0ee5f85091623089a548b8abed0
wrapper path (executed) : C:\Users\Angad\Desktop\SummerBIOIN\Project14-T2PW\docs\pwml_recovery_sprint\evidence\bounded_run.py
wrapper vs HEAD         : clean  @ 59af52b0bd609800bbb6206033b849df3d9cc0cd  [git, worktree dirty=True]
label                   : j413-agg
command                 : C:\Users\Angad\Desktop\SummerBIOIN\Project14-T2PW\slim\.venv\Scripts\python.exe -u C:/t/slimfetch/j413/agg.py
cwd                     : C:/t/frz-b058/slim
root PID / process group: 31772 / None
isolation               : windows_job_object(KILL_ON_JOB_CLOSE)
timeout                 : 300 s
duration                : 0.75 s
exit reason             : completed
exit code (real)        : 0
returned code           : 0
descendants observed    : 1  52524:python.exe
descendants terminated  : 1  52524
graceful attempted      : False
forced                  : False
FINAL SURVIVING COUNT   : 0
cleanup                 : success
json report             : C:/t/slimfetch/j413/wrap/agg.json
json report written     : True
pre-existing (reported, NEVER killed): 5
================================================

## Lost steps: what the new runs hold (lost_chk.out)
- 507 L-Met -> SAM (R00177): new runs hold it solid and backed, but with a wrong extra product (S-adenosylhomocysteine) merged in, so the id token does not match. Not lost as a step; the new form is wrong or unclear (a product that is not in the reaction).
- 508 7-O-acetylsalutaridinol -> thebaine (RHEA:56908): no reaction cites it in either new run. Absent. Right in old (record and species gene).
- 512 dihydrobiopterin -> BH4 (R01793): absent in both new runs. Real, record and human gene pass; a salvage step, so right or another sub-pathway (unclear).
- 515 versiconal -> versicolorin B (R10402): present in both new runs but possible (dashed). Right in old.
- 524 malate -> oxaloacetate (R00342): present in both new runs but possible (dashed, NAD written without the plus). Right in old.
- 403 glyoxylate + alanine -> glycine + pyruvate (RHEA:24248): absent in both new runs. Real, human gene passes; belongs to glyoxylate metabolism, so right or another pathway (unclear).
- Gained (8, by record, not judged further): 515 versicolorin B -> A (R10479) and A -> demethylsterigmatocystin (R10481) are present but not backed in old (part b cannot); 412 taxifolin -> quercetin (R02160), 524 glycolaldehyde -> glycolate (R01333) and 2-phosphoglycolate -> glycolate (R01334), 516 ectoine -> N-acetyl-diaminobutyrate (R09800) and 512 6-pyruvoyl-tetrahydropterin -> BH4 (R08208) have a record match in the table and no matching solid step in old; 515 hexanoyl-CoA + malonyl-CoA -> norsolorinic acid anthrone has no record (paper quote only): unclear. Whether each belongs to its pathway was not read beyond part c passing.

## Other notes
- Rows 404, 406, 410 have no cached KEGG reference lists (map00785, M00089, M00552), so part c is cannot for every step and none can be backed, in all four runs. The obscure totals therefore carry 3 rows of 0 on both sides.
- Rows 401 (failed in o1, o2, n1; n2 has 4 steps, none backed) and 409 (0 steps in all four runs) add nothing to either side except as stated; totals without 401 are in agg.out.
- Rows 503 and 408 have 0 backed in all four runs (same on both sides).

## Tables
Per-row tables for both sets, totals with and without 401, and the M3 lists are in `agg.out` (copied below).

### standard (30): 30 rows
| run | solid | backed | backed by a paper | backed share |
|---|---|---|---|---|
| gemma@o1 | 337 | 253 | 34 | 75.1% |
| gemma@o2 | 331 | 254 | 33 | 76.7% |
| gemma@n1 | 367 | 266 | 58 | 72.5% |
| gemma@n2 | 360 | 253 | 54 | 70.3% |
M1: mean new paper-backed minus mean old = +22.5; threshold max(5, gap 1) = 5: **pass**
M2: mean share new minus old = -4.53 points (limit -3): **no**
### standard (30) without row 401: 29 rows
| run | solid | backed | backed by a paper | backed share |
|---|---|---|---|---|
| gemma@o1 | 337 | 253 | 34 | 75.1% |
| gemma@o2 | 331 | 254 | 33 | 76.7% |
| gemma@n1 | 367 | 266 | 58 | 72.5% |
| gemma@n2 | 356 | 253 | 54 | 71.1% |
M1: mean new paper-backed minus mean old = +22.5; threshold max(5, gap 1) = 5: **pass**
M2: mean share new minus old = -4.13 points (limit -3): **no**
### M3 standard (30)
**lost (backed in both old, in neither new)**: 6
- 507: L-Methionine -> S-Adenosyl-L-methionine + Orthophosphate + Diphosphate [KEGG R00177, KEGG R00177] (no matching solid step)
- 508: 7-O-Acetylsalutaridinol -> thebaine + acetate [Rhea RHEA:56908, Rhea RHEA:56908] (no matching solid step)
- 512: dihydrobiopterin -> BH(4) [KEGG R01793] (no matching solid step)
- 515: Versiconal -> Versicolorin B [KEGG R10402, KEGG R10402] (no matching solid step)
- 524: malate -> Oxaloacetate [KEGG R00342, KEGG R00342, Rhea RHEA:21432] (no matching solid step)
- 403: Glyoxylate + alanine -> glycine + pyruvate [Rhea RHEA:24248, Rhea RHEA:24248] (no matching solid step)
**gained (backed in both new, in neither old)**: 8
- 512: 6-Pyruvoyltetrahydropterin -> BH4 [KEGG R08208] (no matching solid step)
- 515: versicolorin A -> demethylsterigmatocystin [KEGG R10481, KEGG R10481] (present, not backed: pass/cannot/pass; pass/cannot/pass)
- 515: hexanoyl-CoA + malonyl-CoA -> norsolorinic acid anthrone [no record] (no matching solid step)
- 515: versicolorin B -> versicolorin A [KEGG R10479, KEGG R10479, Rhea RHEA:35743, Rhea RHEA:35743] (present, not backed: pass/cannot/pass; pass/cannot/pass)
- 516: ectoine -> N(alpha)-Acetyl-L-2,4-diaminobutyrate [KEGG R09800, Rhea RHEA:52304] (no matching solid step)
- 524: glycolaldehyde -> glycolate [KEGG R01333, Rhea RHEA:20001] (no matching solid step)
- 524: 2-Phosphoglycolate -> glycolate [KEGG R01334] (no matching solid step)
- 412: Taxifolin + 2-Oxoglutarate -> quercetin + Succinate [KEGG R02160] (no matching solid step)
### Per-row standard (30)
| row | o1 solid/backed/paper | o2 solid/backed/paper | n1 solid/backed/paper | n2 solid/backed/paper |
|---|---|---|---|---|
| 501 | 36/32/0 | 35/32/0 | 38/32/0 | 35/27/0 |
| 502 | 20/15/1 | 20/15/1 | 19/15/1 | 19/15/1 |
| 503 | 15/0/0 | 8/0/0 | 15/0/0 | 9/0/0 |
| 504 | 14/11/1 | 12/11/1 | 12/11/1 | 12/11/1 |
| 505 | 8/8/2 | 7/7/2 | 7/7/2 | 7/7/2 |
| 506 | 10/9/1 | 10/8/3 | 11/10/1 | 10/8/2 |
| 507 | 3/3/1 | 4/4/0 | 3/3/2 | 4/4/2 |
| 508 | 20/11/5 | 17/12/8 | 16/11/10 | 15/11/10 |
| 509 | 8/5/2 | 7/7/0 | 10/5/2 | 10/5/2 |
| 510 | 5/5/0 | 5/5/0 | 5/5/0 | 5/5/0 |
| 511 | 9/4/0 | 9/4/0 | 10/4/0 | 9/4/0 |
| 512 | 5/5/0 | 6/6/0 | 6/6/0 | 8/8/2 |
| 513 | 4/4/0 | 5/3/0 | 3/3/0 | 4/3/0 |
| 514 | 5/4/2 | 5/4/1 | 9/4/3 | 9/3/2 |
| 515 | 25/21/0 | 25/21/0 | 29/23/6 | 29/24/6 |
| 516 | 7/5/0 | 9/5/0 | 7/6/1 | 7/6/0 |
| 517 | 10/10/1 | 9/9/1 | 12/10/2 | 11/10/2 |
| 518 | 7/3/0 | 7/3/0 | 6/3/0 | 6/3/0 |
| 519 | 10/8/2 | 10/7/1 | 10/9/2 | 10/7/1 |
| 520 | 8/4/1 | 8/4/2 | 9/5/2 | 6/3/1 |
| 521 | 9/8/2 | 9/8/2 | 9/8/2 | 9/8/2 |
| 522 | 7/4/2 | 12/5/1 | 7/4/1 | 7/4/2 |
| 523 | 9/6/4 | 9/4/4 | 9/6/4 | 10/2/1 |
| 524 | 9/9/1 | 9/9/1 | 17/13/6 | 15/10/3 |
| 525 | 4/4/2 | 5/4/1 | 5/4/2 | 5/4/2 |
| 401 | 0/0/0 | 0/0/0 | 0/0/0 | 4/0/0 |
| 403 | 44/39/3 | 41/39/3 | 44/37/5 | 41/37/5 |
| 408 | 7/0/0 | 7/0/0 | 7/0/0 | 7/0/0 |
| 411 | 13/11/1 | 13/11/1 | 17/14/1 | 22/14/3 |
| 412 | 6/5/0 | 8/7/0 | 15/8/2 | 15/10/2 |
### obscure (12): 12 rows
| run | solid | backed | backed by a paper | backed share |
|---|---|---|---|---|
| gemma@o1 | 122 | 55 | 4 | 45.1% |
| gemma@o2 | 118 | 57 | 4 | 48.3% |
| gemma@n1 | 142 | 59 | 8 | 41.5% |
| gemma@n2 | 143 | 61 | 10 | 42.7% |
M1: mean new paper-backed minus mean old = +5.0; threshold max(5, gap 0) = 5: **no**
M2: mean share new minus old = -4.59 points (limit -3): **no**
### obscure (12) without row 401: 11 rows
| run | solid | backed | backed by a paper | backed share |
|---|---|---|---|---|
| gemma@o1 | 122 | 55 | 4 | 45.1% |
| gemma@o2 | 118 | 57 | 4 | 48.3% |
| gemma@n1 | 142 | 59 | 8 | 41.5% |
| gemma@n2 | 139 | 61 | 10 | 43.9% |
M1: mean new paper-backed minus mean old = +5.0; threshold max(5, gap 0) = 5: **no**
M2: mean share new minus old = -3.98 points (limit -3): **no**
### M3 obscure (12)
**lost (backed in both old, in neither new)**: 1
- 403: Glyoxylate + alanine -> glycine + pyruvate [Rhea RHEA:24248, Rhea RHEA:24248] (no matching solid step)
**gained (backed in both new, in neither old)**: 1
- 412: Taxifolin + 2-Oxoglutarate -> quercetin + Succinate [KEGG R02160] (no matching solid step)
### Per-row obscure (12)
| row | o1 solid/backed/paper | o2 solid/backed/paper | n1 solid/backed/paper | n2 solid/backed/paper |
|---|---|---|---|---|
| 401 | 0/0/0 | 0/0/0 | 0/0/0 | 4/0/0 |
| 402 | 8/0/0 | 3/0/0 | 18/0/0 | 10/0/0 |
| 403 | 44/39/3 | 41/39/3 | 44/37/5 | 41/37/5 |
| 404 | 7/0/0 (c cannot) | 10/0/0 (c cannot) | 6/0/0 (c cannot) | 5/0/0 (c cannot) |
| 406 | 19/0/0 (c cannot) | 19/0/0 (c cannot) | 19/0/0 (c cannot) | 19/0/0 (c cannot) |
| 407 | 5/0/0 | 5/0/0 | 5/0/0 | 5/0/0 |
| 408 | 7/0/0 | 7/0/0 | 7/0/0 | 7/0/0 |
| 409 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| 410 | 7/0/0 (c cannot) | 6/0/0 (c cannot) | 7/0/0 (c cannot) | 11/0/0 (c cannot) |
| 411 | 13/11/1 | 13/11/1 | 17/14/1 | 22/14/3 |
| 412 | 6/5/0 | 8/7/0 | 15/8/2 | 15/10/2 |
| 413 | 6/0/0 | 6/0/0 | 4/0/0 | 4/0/0 |
### cannot counts per run (uncached KEGG answer)
- gemma@o1: whole rows unscored []; steps with b cannot for an uncached gene list: 0; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 88 of 389; rows with no finished run: []
- gemma@o2: whole rows unscored []; steps with b cannot for an uncached gene list: 1; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 81 of 380; rows with no finished run: []
- gemma@n1: whole rows unscored []; steps with b cannot for an uncached gene list: 2; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 95 of 426; rows with no finished run: []
- gemma@n2: whole rows unscored []; steps with b cannot for an uncached gene list: 5; rows whose reference list (part c) was uncached: ['404', '406', '410']; steps with a cannot and no fail (any reason): 86 of 414; rows with no finished run: []
Uncached KEGG requests, distinct:
- https://rest.kegg.jp/link/afv/ec:1.2.1.105
- https://rest.kegg.jp/link/ath/ec:2.3.1.156
- https://rest.kegg.jp/link/compound/map00785
- https://rest.kegg.jp/link/compound/md:M00089
- https://rest.kegg.jp/link/compound/md:M00552
- https://rest.kegg.jp/link/hsa/ec:2.7.1.111
- https://rest.kegg.jp/link/mmg/ec:2.3.1.111
- https://rest.kegg.jp/link/rn/cpd:C01506+cpd:C15588

## kscore (as is)
See the four TOTAL lines above (found, by paper, extra). Raw: kscore.out.
