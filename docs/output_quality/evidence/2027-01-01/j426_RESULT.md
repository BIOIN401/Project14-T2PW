# Job 426 RESULT (written as it goes)
Branch slim/fetch-j426 (worktree wt415). Commits de175b08 (list, key, README) and cf906063 (README count fix), both before any run. No code change: 0 lines in t2pw_slim and tests.
Usage reading before the first batch: 4% of the week. Round spend read before the batch (C:/t/r4 logs, DONE cost total): 7.55 of the 9.00 cap.

## The list (rows 526 to 555)
Files: C:/t/r4/well3.py (list and clash check), std2.txt (n||name|org|module), well2.txt (n||name|org), kgold2.json (key). Copies on the branch: docs/output_quality/evidence/2026-12-31/standard/standard_kegg2.txt, kegg_answer2.json, README.md section.
Method as well.py and well2.py, plus a word match against the repo's topics_*.txt files (the old package topics). About 70 candidate KEGG modules looked at, 30 kept. Not checked against the closed list new30.
Key built with kgold2.py (copy of kgold.py, paths only): one process, one request at a time through the machine-wide fetcher. No 403.
Two swaps, both before any run: Vinblastine (Catharanthus roseus) dropped, KEGG has no organism code for it, crashed the key script; Lycopene (E. coli, M00097) dropped, 0 of 12 steps have an E. coli gene, nothing could be scored. Row 546 is UDP-GlcNAc biosynthesis (E. coli, M00909).
Key: all 30 rows have a key, 18 species. Steps per row 2 to 22; small ones: 529 (2), 534 (3), 551 (3), 552 (3).

## Scripts (in C:/t/slimfetch/j426/)
mods.py (module list), orgcheck.py (KEGG organism codes), kgold2.py, play426.py (play423 reading well2.txt), row426.sh, std426.sh (P=2), kscore426.py, gap426.py (key kgold2.json), agg426.py (rows 526-555, arms w1 and w2).

## Finishing coder (2027-01-01 02:xx): scoring
Scorers: score426.py (copy of j413/score.py; KEGG requests allowed through the fetcher's throttle, one process, because 28 of 30 w1 rows first came out "KEGG not cached"; those rows were rescored, w1 rows 553 and 555 had no misses), agg426.py <new|old>, kscore426.py, gap426.py. Old 30 scored again with agg426.py old, r4/kscore.py, j414/gap.py on b1, b2 (same numbers as j423).
Old set note: the old key (kgold.json) covers 25 KEGG rows, so found-of-key and gap are over 25 rows; precision and connectivity over the 30 (501-525 and 401 403 408 411 412).
Old 30 (b1, b2): solid 340/344, backed 254/260 (74.7%, 75.6%); found 155 and 160 of 183; title made 16, 16; failed 1, 1; pieces 39, 36; largest gap 1, 1; gaps over two 0, 0.
New 30 w1 (done): found 171 of 212; whole 23, half 4, not 3; extra 102; paper read in 28 of 30; largest gap 4, gaps over two 1; KEGG lookup-failed ("cannot join") 23.

## Run w2 finish and final tables (2027-01-01 02:45)
w2 runner finished on its own (waitw2.sh waited until no play426.py gemma@w2 process). Logs gemma@w2_540 and _541 deleted, rows rerun alone through row426.sh: both replayed from the arm cache (0 live calls, because the overwritten runs had already filled it), same result lines as before (540 solid 13/17; 541 solid 15/53). So w2 is not a fully fresh cache for those two rows. Failed rows: 0 in w1 and 0 in w2. 0 survivors in every scoring wrapper.
Output files: agg_new.out, agg_old.out, ks_new.out, ks_old.out, gap_new.out, gap_old.out, score_w2.out (all in this folder).

### New 30 (rows 526-555, KEGG key kgold2.json, 212 key steps with a gene)
| mark | w1 | w2 |
|---|---|---|
| found of key | 171 | 170 |
| whole (>=80%) / half / not | 23 / 4 / 3 | 23 / 4 / 3 |
| extra solid steps | 102 | 101 |
| solid / backed (share) | 278 / 203 (73.0%) | 273 / 199 (72.9%) |
| by paper (backed) | 32 | 28 |
| rows with a paper read in | 28 | 30 |
| pieces (30 rows) | 51 | 48 |
| largest gap / gaps over two | 4 / 1 | 4 / 1 |
| title made | 15 | 16 |
| failed rows | 0 | 0 |
Rows where found differs between w1 and w2: 528 (19 v 20), 537 (10 v 9), 543 (1 v 0), 545 (7 v 6), 548 (5 v 6), 553 (7 v 8), 554 (5 v 4): run to run drift.
Expected marks: key for all 30 yes; at most 1 failed row per run: yes (0); paper read in at least 20 of 30: yes (28, 30).

### Old 30 (b1, b2; 501-525 and 401 403 408 411 412; old key covers 25 rows)
| mark | b1 | b2 |
|---|---|---|
| found of key (25 rows) | 155 of 183 | 160 of 183 |
| solid / backed (share) | 340 / 254 (74.7%) | 344 / 260 (75.6%) |
| pieces | 39 | 36 |
| largest gap / gaps over two | 1 / 0 | 1 / 0 |
| title made / failed | 16 / 1 | 16 / 1 |
New rows are harder than old ones on gaps (largest 4, one gap over two, in both runs) and 2 points lower on backed share. Not one average over both. The closed list new30 and the obscure CSV rows were not involved.
Not done: no per-step right/wrong labelling (no step was gained or lost, there is no change under test). Cost of w1 and w2 in DONE lines of C:/t/r4/log/gemma@w{1,2}_5*.log.
