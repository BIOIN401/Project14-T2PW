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

## Part 1, result (2026-12-30)
Old 803166dc against new a44c00e8, 10 unused names, two runs a side, 40 runs. All exited 0. Script counts only, no AI verdict on any pathway.

"8/4" means 8 confirmed steps and 4 faded. Only h_253 differs between old and new.
| Row | Pathway | Run 1 old | Run 1 new | Run 2 old | Run 2 new | Title molecule made by a confirmed step |
|---|---|---|---|---|---|---|
| h_253 | Dethiobiotin | 6/7, 3 pieces | **5/7**, 3 pieces | 3/4, 2 pieces | 3/4, 2 pieces | yes |
| h_276 | orotidine-5'-phosphate | 8/0, 1 piece | same | 0/0 | same | run 1 yes, run 2 no steps |
| h_279 | 4-methyl-5-(β-hydroxyethyl)thiazole | 8/4, 2 pieces | same | 6/7, 2 pieces | same | no molecule matched the title |
| h_280 | 4-methyl-5-(2-phosphonooxyethyl)thiazole | 1/0 | same | 1/0 | same | no molecule matched the title |
| h_282 | Polyethylene glycol | 0/0 | same | 0/0 | same | no steps |
| h_283 | 2-Aminoacrylic acid | 0/0 | same | 0/0 | same | no steps |
| h_286 | 2,3,4,5-tetrahydrodipicolinate | 7/1, 1 piece | same | 7/1, 1 piece | same | yes |
| h_288 | 3-methyl-2-oxopentanoate | 11/5, 1 piece | same | 11/5, 1 piece | same | yes, see below |
| h_289 | 4-hydroxymandelonitrile | 0/1 | same | 0/0 | same | no, a faded step only |
| h_291 | 2,5-diamino-6-(5-phospho-D-ribosylamino)pyrimidin-4(3H)-one | 11/0, 1 piece | same | 9/0, 1 piece | same | yes |

**h_253, 6 to 5: a repeat joined, not a step lost.** The old run held KEGG R03182 twice, once short from the paper and once full from KEGG. The new run gives the short one its cofactors and joins the two (rule on record: "the same main molecules and place"). The repeat counter had missed it, because the short one's start molecule had no KEGG id. In run 2 neither side had the second copy.
**h_288: the page's "yes" is right.** RHEA:27694 makes the (S) form of the title molecule. `count.py` takes only the closest name match, which a faded step makes, so it said "faded only". The batch counts therefore use the page's own answer.

| Mark | Result |
|---|---|
| L1 new side fails where the old did not | 0, met. Status is the same in all 20 pairs |
| L2 better minus worse, both runs | 0 better, 0 worse: **not met** |
| L3 confirmed steps lost in both runs | 0, met |
| L4 cost | met by inference: the new side paid $0.00002, so almost every question was one the old side had already asked. First prices were not added up. Old side $0.071 for 20 runs |

**What it says.** The merged jobs did no harm on these ten, and did not make the pathways fuller either: one repeat fewer in one run of twenty. Most of the merged work changes what the page and the SBML say, which these counts do not measure. Two runs of the same code differ far more than old and new do (h_276 went from 8 steps to none).
