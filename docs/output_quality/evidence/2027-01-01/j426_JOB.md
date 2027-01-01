# Job 426 (round 5, arm 4): the standard set from 30 to 60 well-studied pathways
Worktree C:/t/slimfetch/wt415, branch slim/fetch-j426 (from slim/loop 2f3f0496). Scratch C:/t/slimfetch/j426/. Common rules: C:/t/slimfetch/ROUND5_COMMON.md.
Files you may add or change: docs/output_quality/evidence/2026-12-31/standard/ (README.md, a new list file, the answer key) on your branch only; run lists and keys in C:/t/r4 as NEW files (do not edit well.txt, std.txt or kgold.json, which other work reads).

Task: 30 more well-studied pathways, rows 526 to 555. Each has a curated answer, a KEGG module (reactions, and whether KEGG lists a gene of the species for each, as kegg_answer.json does) or a PathBank pathway, and each is given in the species it is actually studied in (the species written beside the name as input). Read the existing README.md, standard_kegg.txt, kegg_answer.json and C:/t/r4/well.py, well2.py, kgold.py first and follow their method.
Drop a name whose words clash with a set used before (well.py's check) or that the old package had as a topic. Not checked against the closed list new30: say so.
Write the names, species and answer key, and commit them on your branch, BEFORE any run. Nothing is tuned on them.
Then the base reading: two runs of slim/loop code (C:/t/frz-7803b) on the 30 new rows, each run with its own fresh model cache (arms gemma@w1, gemma@w2 under C:/t/r4/llm and C:/t/r4/out), P=2.
Report the new 30 as their own table (found of the key, nearly whole / half / not, extra, backed share, pieces, largest gap and gaps over two, title made, failed rows), beside the old 30 as a separate table. Never one average over both, and never mixed with the obscure CSV rows.
Expected before the run (not gates): a key for all 30; at most 1 failed row per run; a paper read in at least 20 of 30.
KEGG requests only through the machine-wide limit in COMMON_LOOP.md.
