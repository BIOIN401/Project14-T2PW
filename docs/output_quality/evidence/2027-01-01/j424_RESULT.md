Decision: KEPT the earlier coder's edits to backed.py and test_backed.py after reading them against the brief (one change: a redundant `not full` dropped in the new branch, because the complete-EC case returns earlier). All rows were rescored from scratch with the committed code (old rows deleted first).

# Job 424: precision scorer gets the ortholog route (A239)
Change (slim/tests/set/backed.py): species_part takes the step's own KEGG reaction ids (only those that matched by part a, `used`), and when nothing else proves the species (no complete EC, no compound-reaction gene, no own UniProt) tests `ko_genes` for a gene of the species. Gene passes; none or uncached stays "cannot". Complete-EC steps are untouched. Lines: backed.py +12 -3 (388 of 400), test +7.
Scripts: score.py, cmp.py (this folder). Rows: rows/<run>/. Output: cmp.out, score_*.out. KEGG cache only (uncached request = step stays cannot, never fail).

## Per run (standard 30 rows)
| run | solid | backed old | backed new | share old | share new |
|---|---|---|---|---|---|
| o1 | 337 | 253 | 257 | 75.07 | 76.26 |
| o2 | 331 | 254 | 259 | 76.74 | 78.25 |
| b1 | 340 | 254 | 258 | 74.71 | 75.88 |
| b2 | 344 | 260 | 265 | 75.58 | 77.03 |
| k1 | 344 | 255 | 259 | 74.13 | 75.29 |
| k2 | 342 | 255 | 260 | 74.56 | 76.02 |
Solid counts are identical old and new (same step ids in every row).

## Marks
1. Right by record: the newly backed steps are 502 coniferaldehyde and coniferyl alcohol 5-hydroxylation (R06572, R06573, K09755, ath AT4G36220, right); 515 R10477 (K24855, afv AFLA_006287, right); 518 R11662 prodigiosin synthetase step (K21787, smw SMWW4_v1c11020, right). One unclear: 516 r9 aspartate-semialdehyde -> aspartate (R09805, K15786, hel HELO_3662, in o2, b2, k2): the reaction and gene are real, but an oxidation of the semialdehyde to aspartate is not a step of ectoine synthesis (real but another pathway). Parts a and c already passed it, so part b only stops hiding it; it is not a new fault of this change. Three steps (503 r45 to r47, R08754 to R08756, K10960, ath AT1G74470) gain part b but stay unbacked (part a or c not pass).
2. No step goes from pass to fail or cannot on any part: "lost a pass: []" (cmp.out). PASS.
3. Unit tests: 806 passed (805 + 1 new), 0 survivors. PASS.
Mark 1 is met except the 516 step, which I label unclear; decide if that counts.

## Job 423's reading does NOT hold on this cache
The three 518 steps (R11665, R11670, R11672) stay "cannot": KEGG link/ko answers for R11665 (in a batch), R11667, R11661, R11670, R11672, R11668+R11669, R10476, R10479, R10481 are not in the cache (score_*.out "missed"; 6 to 10 steps per run). job 423's ortho_steps found them through module M00837 ORTHOLOGY, a request the scorer does not make. So the three steps cannot be judged cache-only. About 10 live link/ko requests (one at a time) would settle it; the brief allows cache only, so the main session decides.
Precision mark re-read (k against b, not changed): old ruler b1 74.71 -> k1 74.13, b2 75.58 -> k2 74.56 (mean base 75.14, fix 74.34). New ruler b1 75.88 -> k1 75.29, b2 77.03 -> k2 76.02 (mean base 76.46, fix 75.66). The fix is below base on both rulers, by 0.6 to 1.0 points; the new ruler does not change the sign.

## Not done
ERRORS.md row not edited (not in my file list); text: "A239 ruled yes: backed.py species test takes the KEGG ortholog route for steps with no complete EC; 7 steps gain part b across six runs, none lost; 3 prodigiosin steps of job 423 need uncached link/ko answers." Weekly usage reading not taken (no model calls).
