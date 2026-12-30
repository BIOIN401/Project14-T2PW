# Job 309: the live check of all merged jobs, and the overnight batch. Written 2026-12-30 before any run
Asked by Angad: "run the planned live check of all merged jobs on unused names, old code against new, with whole pathways compared", and later "run some more papers ove night too".
Names: `C:/t/plant50/night/rows.txt`, made by `mk.py`: his CSV after row 251, without the 184 rows marked "not in Arabidopsis", every name of an earlier set left out, in CSV order. `pair.txt` is the first 10.
This replaces `C:/t/plant50/t309/rows.txt`, of which nothing was run: it held names marked as not in the plant.

**Part 1, old against new, on the 10 of pair.txt.** Old 803166dc (`C:/t/frz-8031`), the start of the round. New: slim/loop with the merged jobs, frozen. Two runs a side. new1 starts with a copy of old1's model cache and new2 with old2's, so an unchanged question gets the same answer.
**Part 2, the batch.** All names on the new code, 40 searches, own cache. Limit $1.50. After 5 names the cost is measured and the batch stops there if the rest would go over. The round's cap is $3. Usage stop 90%.
Script counts only (`C:/t/plant50/ideas/cmp.py`, `C:/t/slimfetch/j307/count.py`). No AI reads a pathway for a verdict. Why a pathway is thin is not looked into. Nothing is tuned on these names.

A pathway is **better** when, in both runs, at least one of these improves and none gets worse: title molecule made, pieces, repeats, confirmed steps (a joined repeat is no loss). **Worse** is the reverse. Else same or mixed.
| Mark, part 1 | Pass |
|---|---|
| L1 new side fails or crashes where the old did not | 0 |
| L2 better minus worse | above 0 |
| L3 confirmed steps lost in both runs | 0 unexplained, each listed with the rule that did it |
| L4 cost of the new side, cached answers at their first price | at most 1.25 times the old |
Ten names can show harm or a clear gain. They cannot measure a small one. Two equal runs differed by up to 5 confirmed steps in job 295.
