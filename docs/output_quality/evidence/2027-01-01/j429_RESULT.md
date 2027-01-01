# Job 429 RESULT

## Addition received (coordinator, 02:58), before any pair run
Mark 3 stays as written on all 30 new rows. Also report the same figures on the clean 23 rows (526-555 without 526, 527, 529, 535, 537, 546, 554), beside it, not as a separate mark. Source: C:/t/slimfetch/j426rev/VERDICT.md.

## Built
Commit 55ddad0e: quote_confirm.single_hit and ec_reaction, quote_org.kegg_lines falls back to ec_reaction when no reaction by compounds. Unit tests pass (exit 0). frz-0030c moved to 55ddad0e. Sample replay (mark 1) running on cache copy gemma@o1c429, rows in j429/sample_rows.txt.
fix sha now a24c9b33; first sample run (o1c429) was invalid: links bug, ec_reaction used EC ids

## Verdict: NO (stopped at mark 1, nothing tuned, pair runs not started)
Fix sha a24c9b33 (frz-0030c). Replay: 12 sample rows on a copy of gemma@o1's cache (gemma@o1d429), real run(), live model calls 0 to 26 per row (drift, cost about 0.07 total). Usage 4% at start.
Dead end 1: first replay (55ddad0e, arm o1c429) invalid, ec_reaction read EC ids for reaction ids (links bug). Fixed in a24c9b33; a pure test could not see it.
Sample steps in the replay (saved o1 steps are not reproduced one to one, the run drifted):
- 504 r4 (sample step 8, demethylnaphthoquinols to methylated naphthoquinols, Arabidopsis): BACKED by R09737 (KEGG name: 2-methoxy-6-polyprenyl-1,4-benzoquinol 5-C-methyltransferase, EC 2.1.1.201, ubiquinone side). WRONG by record, other substrate class and pathway. The step lists two ECs, R09736 has no ath gene, so one hit. Its compounds have no KEGG ids, so the compound-set check did not apply.
- 520 r3 (sample step 2), 513 r2 and r7 (step 7 and 10), 506 r5 (step 9): refused as repeats, the same run now holds the KEGG reaction on a database step (R11013 on r13, R02110 on r13, R08973 on r19). Repeat guard works, but backs none of the sample steps: 0 of the 4 right ones.
- 520 r10 (step 1): no reaction by EC in this run (no EC on the step).
Other backs: 503 r1 (HGA + phytyl-PP to "tocopherols", R07500, EC from enzyme) unclear: record product is 2-methyl-6-phytylquinol, step lumps to tocopherols. 513 r5 glycogenin primer R03681 (EC 2.4.1.186) right by record.
Mark 1: fail (0 of the 4 right sample steps backed in replay, one wrong step backed). Marks 2 and 3 not run (the "No" rule). Unit tests: pass on 55ddad0e (exit 0), not rerun on a24c9b33 beyond the one-line fix.
Lines in t2pw_slim: +33 -4 (quote_confirm +19, quote_org +14 -4); tests +19.
Cause of the wrong back: a step with two ECs and no compound ids is decided by which reaction has a gene, with no check that the reaction's substrate fits the step.
ERRORS row text: EC route (job 429) backs a step with no compound ids by any single gene-bearing reaction of its ECs: 504 r4 backed by a ubiquinone reaction; in a fresh run the right steps of job 421 are already held by database steps, so the guard refuses them.
Scripts: row429.sh, play429.py, found.py, show.py, dbg.py, rn.py in C:/t/slimfetch/j429/. Logs: C:/t/r4/log/gemma@o1d429_*.log; runs: C:/t/r4/out/gemma@o1d429.
