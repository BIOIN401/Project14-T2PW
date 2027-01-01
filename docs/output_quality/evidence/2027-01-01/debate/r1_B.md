# Round 1, debater B: FIX THE LOOP
Abbreviations: R5 = docs/output_quality/evidence/2027-01-01/ROUND5.md; j4NN = the j4NN_RESULT.md beside it; R4 = 2026-12-31/ROUND4.md.

## 1. Position, from the records
- The loop decides what the model sees. When it stops early, steps it had found are gone. Row 501 lost six right backed steps (R07889 to R07898) when the loop made 6 calls, proposed 0 and stopped. The base made 13 calls and proposed 14. This happened 3 of 3 times from o2's cache (R4, job 423; ERRORS A240).
- The cause is in the code, not in the biology. Of the 6 searches that counted as "dry", 5 showed no record at all. `_counts` returns True for an empty answer (j425, Cause). Over 602 saved runs there were 141 dry stops, and 128 of them hold such a call (j425, Count).
- The fix is built and small: t2pw_slim +7 -6, tests +5 -5, branch slim/fetch-j425 at 6ae2eac6. On two old-30 pairs, dry stops fell from 10 to 2. It gained 9 steps (6 right, 2 repeats, 1 unclear), with 0 wrong and 0 lost (j425, table and label list).
- It failed on the ruler, not on the biology. Job 427 rescored both pairs in one pass. Backed count went up in each pair: 264 to 265 and 271 to 273. With every unbacked addition taken out, the share sits at or above base (77.71 vs 77.65, 78.90 vs 78.78) (j427, tables).
- Job 429 makes paper steps solid, which is exactly how A240 started: a step turned solid, the opening state changed, and the loop stopped early (A240 cause 1). So without this fix, job 429's gains can cost right steps elsewhere. The 423b pair shows the loss is large enough to flip a pair: -0.42 came from the stop alone (j427, 423b row).
- The headroom is still there on the new set. On the same slim/loop code, the saved runs show dry stops in 2 rows of w1 (531, 536) and 5 rows of w2 (527, 541, 546, 547, 553). I counted these by grepping C:/t/r4/out/gemma@w{1,2}/runs/*/agent.jsonl, read-only.

## 2. The one next job (job 430, after job 429's verdict)
- What it changes: no new code. Job 425's rule goes onto slim/loop as it stands after job 429's verdict (with 429 if merged): an empty search answer does not count toward the dry stop. The diff is the reviewed +7 -6 (rebased), plus one Opus review of that diff.
- Measurement: the new 30 (526 to 555), two pairs. Fix runs start from copies of the gemma@w1 and gemma@w2 caches. Each base run uses a copy of its fix run's finished cache, so it makes 0 live model calls. The old 30 is not rerun, because job 427 already scored both 425 pairs there in one pass. If job 429 merges, the old 30 is rerun as two pairs in the same way.
- Same scoring pass: score each pair's base and fix together in one process, after both finish. Run the scorer twice. The first pass fills the KEGG cache. Report the second pass and check it made 0 live KEGG requests. Never compare against rows from another pass.
- Marks, fixed now:
  M1, 0 gained steps wrong by record.
  M2, backed count not below base in each pair, with the share reported under both versions of the mark.
  M3, mean pieces not above base and no title row lost.
  M4, largest gap and gaps over two not up.
  M5, dry stops lower than base in both pairs, and 0 right steps lost to a stop.
  Every gained or lost step is labelled from its record.
- Cost: 120 row runs (60 fix, 60 base at 0 live calls), at most 2 rows at once. Job 425's two pairs cost 0.034 in all (j425 table), so I expect 0.03 to 0.06, inside the 0.77 left under 9.00 (R5 arm 4: 8.23 used). Weekly usage was 4% (j426).

## 3. Prediction, stated now
- Dry stops: base 2 to 5 per run, fix 0 to 1 (old 30: 4 and 6 went to 1 and 1).
- Solid steps gained per pair: +2 to +5, at least half right by record, 0 wrong, 0 right lost.
- Backed count per pair: +0 to +3. Share per pair: 0 to -0.7 points, because right steps the scorer cannot back pull down a base near 73% (j426: 73.0, 72.9).
- Pieces: 0 plus or minus 1. Gaps unchanged (the gap of 4 in row 543 is a lumped key step, not a loop matter: j426 notes).
- Why this reads through the 50-step drift: that drift is between independent live runs. In a pair on one model cache, the rows the change does not touch come out identical: 28 of 30 and 26 of 30 in job 425 (j425, "Rows with the same solid steps"). The measure is a per-step labelled diff inside each pair, where a row that did not change shows 0. It is not a share against an older run. The two-pass scoring removes the cache drift (3 backed steps in a morning, R5 job 427 caution).

## 4. What would change my mind
- If job 430 shows fix dry stops not lower in both pairs, or at most 1 gained right step per pair, the loop's early stop is no longer where the steps are lost.
- If any gained step is wrong by its record, the fix lets in error, and I drop it.
- If job 429's two old-30 pairs show no A240 event, meaning no row where the fix run stops earlier and loses right steps, my "protects 429" argument fails. If 429 also passes cleanly, species evidence is the better lever and I would move to C.
- Job 425's row 501 result already cuts the other way. With the rule in place, the model asked GO and Rhea and never KEGG, so the halves did not come back (j425, saved case). No general rule should steer that, so I do not propose one.

## 5. Under each version of the backed-share mark
- (i) As written, share not below base: job 425 fails already (-0.61 and -0.56, j427), and job 430 will likely fail too, because right unbacked additions lower a share near 73%. Under (i) I would not ask to merge. I would run job 430 only if job 429's pairs show an A240 loss. Then the fix wins back backed steps and can raise the share.
- (ii) Job 427's version: job 425 already passes precision on the old 30 (backed 265 vs 264 and 273 vs 271, 0 wrong). It misses pieces by +1 in pair b, through row 504's one unclear step (j425). I would run job 430 and merge if M1 to M5 pass on the new 30.

## 6. The strongest case against my position
Loop changes have a thin record here. Job 141's extra turn on "done" gained 0 steps (A134). Job 152's loose-end search gained 0 right steps and was reverted (A232). Job 425 gained 6 right steps over 60 rows, about 0.1 a row. Most loops end on "done" at 15 to 17 calls at most out of 40 (j425 ends.out), dry stops hit only 2 to 6 rows of 30, and the one big loss (row 501) was not fixed, because the model, not the counter, chose where to look.
