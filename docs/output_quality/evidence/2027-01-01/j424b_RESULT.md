# Job 424b: prodigiosin steps with the missing KEGG answers
Scripts (this folder): fetch.py (one request at a time, pipeline fetcher, shared cache, machine-wide gate), score.py (job 424 score.py, row 518 only, rows/<run>/), cmp.py (full/ = job 424 rows with 518 replaced), cmp.out. Tree wt405 not edited.
Live requests made, 9, no refusal: link/ko for R11661, R11667, R11668+R11669, R11670, R11672, R10476, R10479, R10481 (8), then link/smw/ko:K27675 (1, named by the rescore as the follow-up of an answer just fetched). R11665: its link/ko answer was already cached.

## Steps of row 518 (smw = Serratia)
- R11670 (pigF step, in k1, k2): part b pass, smw SMWW4_v1c10990 via K21786. Parts a, c pass. Backed, right (pig cluster gene).
- R11672 (pigE step, in k1, k2): part b pass, smw SMWW4_v1c11000 via K21778. Backed, right.
- R11665 (pigJ step, r3 in k1, k2): part b stays cannot. The scorer also asks link/rn/cpd:C02575+cpd:C21097 (compound to reaction), not on the list, so not fetched. Not judged.
- Also now part b pass, all six runs: R11667 (K21784, SMWW4_v1c10970), R11668 (K21785, SMWW4_v1c10920), R11661 (K21779, SMWW4_v1c11030). They were "cannot" only for lack of the answer. Right. They were counted pass in job 424's own rows before? No: job 424 rows have them cannot, so they are 3 more backed steps per run (5 in k1, k2).
Job 424's own RESULT read the 518 steps as cannot; with the answers they pass part b. Part b for R11665 is the only open one.

## Backed share, 30 standard rows (job 424 rows -> with answers)
| run | backed | share |
|---|---|---|
| o1 | 257 -> 260 | 76.26 -> 77.15 |
| o2 | 259 -> 262 | 78.25 -> 79.15 |
| b1 | 258 -> 261 | 75.88 -> 76.76 |
| b2 | 265 -> 268 | 77.03 -> 77.91 |
| k1 | 259 -> 264 | 75.29 -> 76.74 |
| k2 | 260 -> 265 | 76.02 -> 77.49 |
Solid counts identical. No step lost a pass (the "lost a pass" list in cmp.out has old and new swapped: read it as gains).

## Job 423 precision mark, re-read (mark not changed)
k1 vs b1: 75.88 -> 75.29 (job 424 rows); with answers 76.76 -> 76.74 (-0.02).
k2 vs b2: 77.03 -> 76.02; with answers 77.91 -> 77.49 (-0.42).
Mean base 77.34, fix 77.11: the fix is 0.23 points below base, so the mark is still not met, but the gap shrank from 0.80 to 0.23. One more fix step (R11665, r3) would add about 0.3 to each k run, not enough to say it would pass.

## Not checked
R11665 part b (needs link/rn/cpd, not on the list). Other uncached KEGG answers in the rows (link/mmg/ec:2.3.1.111, link/compound/map00785, md:M00089, md:M00552) not fetched, they are not on the list. Weekly usage not read (no model calls).
