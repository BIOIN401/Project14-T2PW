# Job 421 (round 5, arm 3; jobs 421 and 422 as one): species evidence routes, counted before any client
Worktree C:/t/slimfetch/wt403, branch slim/fetch-j421 (from slim/loop 2f3f0496), for later code only. Scratch C:/t/slimfetch/j421/ (the sample is already there). Common rules: C:/t/slimfetch/ROUND5_COMMON.md.
This job writes NO client in t2pw_slim. Scripts and notes in the scratch folder only.

Question: for dashed steps that lack species evidence, which outside route would back them?
Sample: C:/t/slimfetch/j421/sample20.json, 20 dashed steps of gemma@o1 (seed 421): 10 of job 417's group A (a paper states it, no database record) and 10 of group C (a record exists, the organism has no KEGG gene by EC). Runs at C:/t/r4/out/gemma@o1/runs/<row>/pathway.json.
Routes, each counted on all 20:
1. the live KEGG organism map of that row's species (e.g. ath00592): does it list the step's reaction? KEGG requests only through the machine-wide limit in COMMON_LOOP.md.
2. Reactome's orthology-inferred events for the species (electronically inferred from human).
3. MetaCyc or BioCyc (the species' own PGDB where one exists). If the site blocks scripts or a page cannot be read, say so and count it as "cannot read"; never judge from memory.
4. (job 422) UniRef50: the cluster of a reviewed enzyme of the step, its members at rest.uniprot.org/uniref/{id}/members, a member of the species counts only if it shares an InterPro domain with the reviewed enzyme.
For each route and step: backs / does not / cannot read, with the record id, and a label from the record: right, real but another pathway, a repeat, wrong, unclear.
Settles as "no" for a route: it backs fewer than 4 of the 20, or it backs any step that is wrong by its record (job 405: homology added wrong enzymes and failed precision).
Pass mark for proposing a client (fixed now): a route backs at least 4 of the 20 with 0 wrong. Report counts per route and per group (A, C). Model calls: none needed; if one is used, say why and its cost.
