# Round 2, debater B (FIX THE LOOP)
Abbreviations: j4NN = docs/output_quality/evidence/2027-01-01/j4NN_RESULT.md; R4 = 2026-12-31/ROUND4.md.
## 1. The other three
**A (measure first).**
- Weakest claim: "three code jobs were decided inside the ruler's noise". The 3-step move was between passes. b1 read 261 in j424b and 264 in j427; k1 read 264 and 267. The same-pass rule already forbids that comparison. Inside job 427's single pass, the verdict rested on step labels from records, and those do not depend on the cache: 0 wrong in 4 pairs, and 423b lost six right steps by name (j427).
- What I accept: there is no A/A pair on record, so "not below base" has no measured floor. A frozen KEGG snapshot makes the same-pass rule hold by construction, and it costs almost nothing.
**C (species).**
- Weakest claims: that a route-1 step passes the scorer "by construction", and the size of its forecast for job 429. Part c (main set) still fails right steps: 525 r9 failed c with a record and a gene (j425 table). The forecast (+8 to +25 solid, share +0.4 to +1.5) rests on 10 group-A steps, 4 of them right (j421). C's own figure says about 77% of group A lacks a complete EC or has a main compound with no id (job 417), and route 1 needs one of those.
- What I accept, and it cuts against me: of job 425's 9 gains only 3 passed all three parts, and of those one was a repeat (525 r8) and one unclear (504 r19). That leaves 1 right and fully backed step out of 9 (j425 table). So the loop mostly feeds the dashed or unbacked pile. C's census at 0 spend is sound.
**D (harden).**
- Weakest claim: "three changes in a row failed, so the marginal job buys little". Job 427 shows those misses come from the mark. 423a was -0.03 on one ruler, and 425a and 425b sit at or above base once the unbacked right additions are out (77.71, 78.90). D's own section 6 concedes this. D also says no replay check exists, yet cites two in its prediction: job 423's bases made 0 live calls (R4), and w2 rows 540 and 541 replayed to the same lines (j426).
- What I accept: nothing from round 5 is merged, and no figure can be quoted until it comes from one recorded cache state.
**Late fact, against my round 1.** Two of my 7 new-set dry-stop rows are repeats of earlier sets: 527 and 546, both in w2. On the clean 23 the dry stops are 2 (w1: 531, 536) and 3 (w2: 541, 547, 553). The ceiling for job 425 on the new set is smaller than I said.
## 2. Revised proposal: an order of jobs, not job 425 now
1. Job 429 runs as ordered.
2. Beside it, A and D merged into one job, "ruler floor". No pipeline or scorer code changes.
   (a) After 429's runs finish, list every KEGG answer the scorer asks for on b1, b2, w1, w2, job 427's 8 runs and 429's 8 runs. Fill the missing ones once, one request at a time through the machine-wide limit. Snapshot the cache and record its hash.
   (b) Run A/A replays: frz-7803b on copies of the finished caches of b1, b2, w1 and w2, at 0 live model calls.
   (c) Score all runs offline from the snapshot, twice, in one process.
   Marks, fixed now, taken from A and D:
   - The two passes agree on every row.
   - Pass 2 has 0 missed requests.
   - Each A/A pair has identical solid steps in at least 29 of 30 rows, backed count within 1, and share within 0.3.
   - Every set is reported apart: old 30, new 30, and the clean 23 of the new set.
   Cost: 0 to 0.02 spend, at most 150 KEGG requests, one Sonnet coder and one Opus review.
3. After job 429's verdict, two free reads from its saved runs:
   - C's census.
   - My A240 check. Among 429's four pairs, count the rows where the fix run ends by dry stop with fewer tool calls than its base, and any right step lost there.
4. Job 425 on the new set, as in my round 1 (marks M1 to M5, two pairs, scored on the snapshot), only if one of these holds:
   - the A240 check finds at least one right step lost to a stop in 429's pairs, or
   - Angad rules for job 427's mark.
   Read it against the A/A floor. Cost 0.03 to 0.06.
Readable through the drift: every pair replays from one model cache. The A/A floor says how much a pair moves with no change at all, and the snapshot makes every comparison one pass.
## 3. Ranking of the round-1 proposals as the next job
1. A: near 0 spend, runs beside job 429, and gives every later read (429 included) a measured floor.
2. D: the same core as A (replay plus frozen ruler). Its write-up waits on the mark ruling and on 429.
3. C: a free census, but it can only run after 429 reports, so it is a follow-up, not the next job.
4. B, mine: a small ceiling (1 of 9 gains right and fully backed; 5 dry stops over two clean-23 runs). It should wait for evidence from 429's logs.
## 4. Consensus I would accept, and what still splits us
- Consensus: job 429 runs, then the "ruler floor" job (A plus D), then C's census and my A240 check, all at about 0 spend. The next build follows whichever of those two free reads shows a pool, under whichever mark Angad rules. The write-up waits for the ruling.
- What still splits me from C and D: if job 429's pairs lose right steps through an early stop, is job 425 worth merging, even though most of what it adds is unbacked?
## 5. If I am wrong
- The revised plan costs one extra free read (the A240 check).
- My round-1 plan, if wrong, would have cost 0.03 to 0.06 of the 0.77 left, one Opus review, and a merge that adds mostly unbacked steps. Under mark (i) that lowers the share by about 0.5.
- The cheapest test is already free: grep the ends of job 429's eight runs (dry stops and tool calls per row, as in j425 ends.out) and diff the solid steps by name. 0 dry-stop losses means the loop is not where steps are lost, and job 425 stays parked.
