# Job 428: debate consensus (four Opus 5.5 agents, two rounds). 2027-01-01
Files: BRIEF.md, POSITIONS.md, r1_A..D.md (positions before reading each other), r2_A..D.md (rebuttals and revised proposals).
Starting positions: A measure first, B fix the loop, C species evidence, D harden and write up.

## Consensus (all four rank A's job first in round 2: A, D, C, B by A, B and C; A, C, D, B by D)
1. Job 429 runs as ordered, marks unchanged.
2. Job 430, no pipeline or scorer code: freeze the ruler and measure the floor.
   a. List every KEGG answer the scorer asks for on b1, b2, w1, w2, job 427's 8 runs and job 429's pair runs. Fill the missing ones once through the machine-wide limit. Snapshot the cache, record its hash.
   b. A/A null: replay frz-7803b on copies of the finished caches of b1, b2, w1, w2 (0 live model calls).
   c. Score everything from the snapshot with live requests off, twice. Report share as written, backed count, share over judgable steps, every backed step lost with a reason. Old 30, clean 23 and the 7 repeat rows apart, never averaged.
   d. C's census (job 417's classify.py) on job 429's fix runs, from the same snapshot.
   Marks fixed now: pass 1 and pass 2 agree on every row; 0 misses in pass 2; per A/A pair 0 live model calls, at least 29 of 30 rows identical (22 of 23), backed count within 1, share within 0.3. If the A/A mark fails, the pair design is noisy and fixing it is the next job. Job 429's verdict is re-read frozen and set beside its own, never in its place.
   Cost: 4 replays at 0 live model calls, 0.00 to 0.02 spend, under 150 KEGG requests, one Sonnet coder, one Opus review.
3. Then the next job is picked by job 429's frozen readings, set by set:
   - 0 wrong and backed count at least 10 per pair above the A/A floor, and the census finds a group outside C-full-EC, D and E of at least 10 dashed steps per run in both runs with a route that met job 421's mark: one more species build.
   - A right step lost to an early stop in job 429's pairs (B's free A240 check on 429's logs), or Angad rules for job 427's mark: job 425 on the old 30 and clean 23 against the A/A floor.
   - Otherwise: the write-up, one page, every figure from job 430's pass with the snapshot hash, under whichever mark Angad picks.

## Why
- Round 5's verdicts were not noise: job 427 was one pass, labels from records, 0 wrong in 4 pairs, and 423b's six lost steps were real. But no A/A pair exists on record, so "not below base" has no measured floor, and job 429 will be judged against none. A frozen snapshot makes the same-pass rule hold by construction.
- B's loop fix did not restore the one case it cites (row 501, 2 of 2: the model asked GO and Rhea, never KEGG), and 1 of its 9 gains was right and fully backed. Its new-set headroom is 2 dry stops a run on clean, fresh rows.
- Species work beyond job 429 rests on a small pool: group C had 0 of 10 on every route, and C's own census is expected to call it closed.
- A write-up now would quote figures from an unreviewed scorer, an unruled mark and a new set with 7 repeat rows.

## Dissent and what still splits them
- Timing (not settled): B and D would start 430's fill and replays beside job 429 and hold only the last pass; A and C would start it after 429's runs. The split is whether 430's KEGG fill and replays may share the machine-wide limit with 429's runs.
- B: if job 429's pairs do lose right steps through an early stop, is job 425 worth merging though most of what it adds is unbacked? B says yes; A, C and D doubt it (1 of 9 gains right and fully backed).
- The stop bar for another build after job 429: D and C say 10 backed per pair above the A/A floor (C moved from its round-1 5). A, in round 2, accepted C's round-1 bar of 5 above the 3-step wobble. B did not set one. The A/A floor decides which bar is defensible.
- A's standing question, answered by 430's A/A result: if the ruler is stable, the next spend goes to the pipeline (B or C), not the ruler.

## If the consensus is wrong
It costs one coder slot, one Opus review, about 0.02 of spend and a delay of about one job. The snapshot and replay record are what the write-up needs anyway, so little is wasted. The larger risk (D): stopping at the write-up while 5 to 15 easy backed steps a round remain.
Cheapest test, 0 spend (A): replay b1 alone from its own cache and score b1 and its replay in one cache-only pass. If all 30 rows match and the backed count is equal, drop the A/A part and keep only fill-and-freeze.
Not ruled, per Angad: the backed-share mark; the debaters said what they would do under each version.
