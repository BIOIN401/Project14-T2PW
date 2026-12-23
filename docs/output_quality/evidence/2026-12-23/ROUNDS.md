# Rounds after the handoff, 2026-12-23

One section per round. Every score is from the same scorer (`e988a64c`), on replays of the 113 saved runs. No model calls.

## Round 1: `e093d124` to `e988a64c`

| Job | Change |
|---|---|
| 126 | A step with no database record is dashed and stays out of the SBML (product owner ruling) |
| 129 | A paper step stays solid when a KEGG reaction joins the same compounds and the organism has the gene |
| 130 | One name per compound in a step, and the enzyme follows the record the molecules came from |
| 131 | A renamed species is found through NCBI |
| 133 | A KEGG step names only enzymes the organism has |
| 134 | Request spacing holds across processes |
| 135 | "A + B" is read as two molecules |
| 136 | An outage is reported as an outage, not as "nothing found" |
| 138 | One KEGG limit for the whole machine, refusals waited out, answers shared between batches |

| Set | Backed before | Backed after | Covered before | Covered after | Covered, dashed counted |
|---|---|---|---|---|---|
| set32 | 329/455 (72%) | 316/357 (89%) | 207/280 | 198/280 (71%) | 228, no change |
| fresh24 | 149/276 (54%) | 134/181 (74%) | 103/277 | 90/277 (32%) | 125, no change |
| dev24 | 264/369 (72%) | 252/290 (87%) | 123/300 | 122/300 (41%) | 139, no change |
| pb36 | 614/746 (82%) | 606/678 (89%) | 396/593 | 393/593 (66%) | 454, no change |
| **Open sets** | **1356/1846 (73%)** | **1308/1506 (87%)** | **829/1450 (57%)** | **803/1450 (55%)** | **946 (65%), no change** |
| hold, totals only | 85/116 (73%) | 80/95 (84%) | 49/135 | 47/135 (35%) | 91, no change |

- The gain in backed comes from dashing, not from new steps: 340 fewer solid steps, 48 of them backed by the scorer. The number of known steps drawn, solid or dashed, is the same in every set.
- Backed is partly circular for job 129's steps: the same kind of KEGG record keeps the step solid and scores it. The hand check of round 1 is the independent figure.
- All 113 rows replayed with no crash and no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows.
- Not shown by a replay: the effect of job 133 on paper searches. It needs a live run.

### KEGG

- Refusals have stopped for code from `e988a64c` on. Live check at 16:23: 4 processes, 48 of 48 requests answered, 0.5 s apart.
- Older trees are outside the limit, also the model comparison's. The change for it is in `C:/t/slimfetch/j138/COMPARISON.md`.
- Known weak spot: if the state file in `~/.t2pw-slim/limit` stays locked for seconds, requests go out unpaced.

### Left out or parked

- Job 132 (KEGG ids from PathBank rows): 53 lines and a PathBank login for 5 more solid steps, none of them known, scores unchanged.
- Job 128 (KEGG map tool): stopped by a safety filter before any edit. Nothing was built.

### Hand check of round 1

60 random solid steps on `e988a64c`, each read against its database record: 51 right, 8 wrong, 1 unclear (85%, 95% range 74% to 92%).
The check before gave 72% (58% to 83%). The ranges overlap, so a gain is likely but not proved. Details in `HAND_CHECK_3.md`.

## Round 2: job 137, `8593f46e`

A compound's name finds the right ChEBI entry, and an outage in the join check is reported.

| | Before (`e988a64c`) | After |
|---|---|---|
| Backed, open sets | 1308/1506 (87%) | 1306/1508 (87%) |
| Covered, open sets | 803/1450 (55%) | 803/1450 (55%) |
| Hold, totals only | 80/95 backed, 47/135 covered | the same |

- The scores do not show the gain. Checked by hand: 18 compounds gain an id, all right, and none changes to a wrong one.
- Solid steps: 2 wrong heme steps replaced by the right ones, 4 real steps added, 2 duplicates folded. The scorer counts 3 of the 4 as outside
  the row's pathway (the two fucose steps in dev24/108, the glutamate step in set32 ketone) and cannot tell on the fourth (pb36/26).
  Fucose to GDP-fucose does fit dev24/108, Nucleotide Sugars Metabolism, so the scorer looks too strict there. Not checked further.
- The replay ran before the review's last fix. The one saved row that fix can touch (fresh24/214) was replayed again on the final code.
- 113 rows, no crash, no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows.
