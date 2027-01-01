# Round 2, debater C (species evidence)

## 1. The other three
A, the weakest claim: "three code jobs in a row were decided inside the ruler's noise". The 3-step move is real (b1 261 in j424b against 264 in j427), but it is a move across passes. Nothing shows noise inside one pass. Job 427 was one pass, and its labels come from records, so the cache cannot move them: 0 wrong in 4 pairs. Job 423b's fall was six right steps really lost (A240), not noise. Job 425 also failed on pieces and on row 501, not only on share (j425_RESULT.md). I accept that no A/A pair exists on record. Job 423's base runs were replays of the fix caches, not slim/loop against itself. So "not below base" has no measured floor, and job 429 will be judged against none.
B, the weakest claim: that the fix protects job 429 from A240. In the one loss B cites, the rule was in place and the six halves still did not come back, 2 of 2, because the model asked GO and Rhea and never KEGG (j425_RESULT.md, saved case). B concedes this in its section 6. Also, B measures on the new 30 only, and 2 of B's 7 new-set dry-stop rows (527, 546) are repeat rows (late fact). I checked B's count myself by grepping agent.jsonl: w1 531, 536; w2 527, 541, 546, 547, 553. It holds. I accept that job 429's pairs must report every early-stop loss. A species gain that costs right steps through the loop fails the goal's test.
D, the weakest claim: that the result is ready to write up. The new-set figures rest on 30 rows, 7 of them repeats, and the list is not merged (late fact). The backed share is a mark Angad has not ruled on, and "77.65 to 78.78" uses job 424's unreviewed scorer. "Three failed, no wrong step" counts job 415, whose steps were never labelled from records (ROUND4.md: quote-not-in-text rose from 22, 24 to 31, 34, cause not tested). I accept that the routes are spent apart from job 429 (j421_RESULT.md). I accept that the replay proof costs 0 spend. I also accept D's bar: 10 or more backed per pair, with 0 wrong, justifies one more species step.

## 2. Revised proposal: one read-only job 430 after job 429's runs, A and D's freeze with my census inside it
a. Frozen KEGG snapshot (A step a, D step B). Fill the scorer's missing answers once, through the machine-wide limit. Copy and hash the cache. Score two passes from the snapshot with live requests off. The runs scored: b1, b2, w1, w2, job 427's 8 runs, and job 429's pair runs, each pair in one pass.
b. A/A null. Replay frz-7803b on copies of the finished caches of b1, b2, w1 and w2, at 0 live model calls.
c. Census (my round 1 job 430). Run job 417's classify.py on job 429's fix runs, read from the same snapshot.
New set: the clean 23 and the 7 repeats are reported apart, and the old 30 apart again. Never averaged. If Angad picks the 30, report the 30 and the 23 both.
Marks, fixed now:
1. Pass 1 and pass 2 agree on every row. 0 misses in pass 2.
2. A/A per pair: solid steps identical in at least 29 of 30 rows (22 of 23). Backed count within 1.
3. Census: a further species client only if one reason group outside C-full-EC, D and E holds at least 10 dashed steps per run, in both runs of a set, and has a route that met job 421's mark.
Then the next job follows from job 429's frozen pair readings, set by set:
- 0 wrong, and backed count above the A/A floor by at least 10 per pair: do what mark 3 says.
- An early-stop loss of right steps in either pair: B's rebased job 425, with B's marks M1 to M5.
- Otherwise: D's write-up, figures from pass 1 only.
Cost: 4 replays at 0 live model calls, about 0.00 to 0.02 spend, under 150 KEGG requests. The census is a script. One Sonnet coder and one Opus review. It fits the 0.77 left under 9.00 (ROUND5.md arm 4) even after job 429.
Readable: replays and pairs come from one model cache, so the 50-step drift of live runs never enters. One snapshot makes the same-pass rule hold by construction, even across days.

## 3. Ranking as the next job
1. A: it gives job 429's verdict a measured floor, at about 0 spend, and it must come before any reading.
2. D: the same replay and ruler, but the write-up comes too early, before job 429, the ruling on the mark, and the 23-or-30 decision.
3. C (mine): a census is worth doing only after job 429, and it costs nothing if it rides inside A's snapshot.
4. B: the one loss it cites was not recovered, the gain was 6 right over 60 rows, and it likely fails mark (i).

## 4. Consensus I would accept, and what still splits us
Consensus: job 429 runs as ordered. Job 430 is the frozen ruler plus the A/A null (A = D), with the census as a section. The job after that is picked by job 429's frozen readings, under the rule in section 2. I would accept D's write-up last.
What still splits us: the bar for one more species step after job 429. I said 5 backed per pair in round 1. D says 10. With no A/A floor, I cannot defend 5, so I take 10 above the floor. What is left is whether D's write-up comes before B's loop job when job 429 shows no early-stop loss. I say yes.

## 5. If my proposal is wrong
Suppose the census wrongly calls species work closed. Then we lose steps in group A that it missed. That is at most what remains of 80 to 95 steps per run, and job 417 found 77% of them have a main compound with no id (job 419: 3 of 114 names resolve). Suppose instead it opens a build that finds nothing. That costs one build job, about 240 row runs and 0.05 to 0.2 spend. The cheapest test: take 20 of group A's leftover steps in job 429's fix runs and check them by hand against KEGG by EC and by compound pair, on the frozen snapshot, as job 421 did. That is 0 runs and about 40 cached requests.
