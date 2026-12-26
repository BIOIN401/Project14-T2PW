# Job 233: steps only one of two equal runs finds. Stopped on cost at half, neither build job started

Five older rows, each run twice on 4dac77a0 with separate empty model caches. All databases answered in all ten runs. The other five rows were not run: the first half cost $0.2214, over the $0.15 cap.
The cost was read only after half one, and the estimate came from smaller rows. Next time read it before every row.

| Row | solid, run one / two | both | one run only |
|---|---|---|---|
| dev24_124 | 15 / 14 | 12 | 5 |
| fresh24_207 | 10 / 10 | 8 | 4 |
| pb36_6 | 59 / 58 | 54 | 9 |
| g_18 | 1 / 1 | 1 | 0 |
| g_20 | 13 / 14 | 13 | 1 |

Blind labels (one AI reader, not reviewed). One-run steps, 19: 11 right, 1 other-joined, 7 repeats, 0 wrong. Found by both, 25 of 88 labelled: 23 right, 1 other-joined, 1 other-loose, 0 wrong.
Three of the 11 were found by both runs and written differently (a proton, ammonia or ammonium), so my pairing split them: pb36_6 s2 and s13, pb36_6 s4 and s9, dev24_124 s5 and s8. Really one-run and right: 8.

Against the marks, which were written for ten rows:
- Search twice and join: needs 10 right. 8 counted properly (11 as the script counted). Not met on five rows. Not settled for ten.
- Two runs must agree: needs half of the one-run steps wrong or loose. 0 of 19. No: agreement would throw away right steps and remove no wrong ones.

What it is worth: a second search adds about 4 right steps over five rows, for twice the money. Not built.
For later tests: on a row that finishes, two equal runs differ by 0 to 5 solid steps each way. Compare steps with protons left out and ammonia the same as ammonium, or a rewording counts as gained and lost.
