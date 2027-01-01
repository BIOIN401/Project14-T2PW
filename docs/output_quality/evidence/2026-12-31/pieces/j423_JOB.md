# Job 423: a partial EC takes the KEGG ortholog route in the frame's gene test
Written 2026-12-31 before any result. Branch slim/fetch-j423, worktree C:/t/slimfetch/wt423, base 7803a322 (no code change since 123287ad, the code of runs gemma@o1 and gemma@o2).

Question (NOW.md, the one question: why are reactions not placed): are module steps drawn dashed only because their EC is partial, while KEGG's ortholog record gives the organism a gene?
Saved case: row 501 (o1) r13, R07887, EC 6.2.1.-, module M00113. The cache links R07887 to K10526 and lists Arabidopsis genes for K10526, yet r13 is dashed as "no gene for EC 6.2.1.-".
Change: `slim/t2pw_slim/lookup/kegg.py` line 309. The ortholog route opened only for a step with no EC. It now opens for a step with no complete EC (d.d.d.d). A step with any complete EC behaves as before.
Settles as "no": no dashed step becomes solid on either rerun, or the ones that do are not right by their record.

Runs: the 30 standard rows, two code-only reruns of the fix (k1 on a copy of o1's model cache, k2 on a copy of o2's), against o1 and o2 as they stand. Same scripts as job 414.
Pass marks (fixed now, not changed after the result), each read on 2 runs a side:
1. Precision: backed share (backed.py via j413/score.py) mean of k1,k2 not below the mean of o1,o2 (75.9). And no newly solid step labelled wrong from its record.
2. Connectivity: pieces total mean not above o1,o2 (38.0); no row where the title molecule is made in both o runs and neither k run.
3. Gap measure (j414/gap.py): largest gap and gaps over two not above o1,o2 (1 and 0).
Coverage (kscore, found of 183) reported only.
Also asked: dashed steps that become solid, by row; and job 417's "no gene" count recounted with the KO route for partial-EC steps.

Amended before any score (22:5x, after the first 3 rerun rows): row 502 reran with 3 papers where o1 had 0 (the paper search answers differently today), so o1 and o2 are not a clean base. Base runs b1 and b2 are added: code 7803a322 on copies of k1's and k2's finished model caches, same shared HTTP cache, so each pair replays the same papers and replies and differs only where the fix changes the state. Marks are read on k1,k2 against b1,b2; the figures against o1,o2 are given beside them. Pass marks unchanged.
