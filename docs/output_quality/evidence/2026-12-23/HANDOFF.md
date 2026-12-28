# Handoff, 2026-12-27, evening

Read `NOW.md` first (rows 106 to 139 are this session), then this. Earlier handoffs are in git history.

## State

- `slim/loop` is pushed. Last code merge is `c3ba3332` (job 279). 742 unit tests pass.
- **On hold since 2026-12-27, Angad's word:** stay where we are and run more papers. No new improvement job and no merge until he says so. No agent runs. He starts the paper batch himself in a new session.
- Parked: **278** (unfinished code 1a633d26, `slim/fetch-j278`) and **280** (free count only, no code, $0 spent). **270** stays unmerged, he has not ruled on it. State of each in `NOW.md`, rows 137 and 139.
- Weekly usage 58% on day 4 of 7, stop at 90%. Paid tests about $0.24 in all this session, cost read before every pathway.
- All labels and readings are AI-made. No person has looked at the new pictures yet.
- Clarity went up. The gaps did not move.

## Merged this session

| What | Before | After |
|---|---|---|
| Chain picture for every pathway with 2 confirmed steps (252, 255, 258) | maps over 25 steps only, main route only | easier than the map in 11 of 12, 0 false notes in 144 |
| One enzyme box per step, all enzymes in `description.md` (251, 254, 256) | 422 boxes in 13 rows | 250, easier in 11 of 13 |
| Water, H+, phosphate small (253 part 1) | 46 big in 81 rows | 6, easier in 7 of 10 |
| Side labels never cover each other (259) | 14 names in 138 rows | 0 |
| "also at R11" under a molecule drawn in two places (257) | no note | easier in 10 of 10, 0 false in 95 rows |
| Chain picture on the first screen, long lists under the map (272) | 0 of 12 pages | 12 of 12, easier in 10 of 12 |
| One enzyme name in text, chain picture and map (275) | 244 and 247 steps differed | 0 |
| Pages that deny a product a confirmed step makes under another name (276) | 16 more than now | 16 mended, 0 false |
| Main route marked on the full map (273) | 0 of 858 steps | 858, easier in 12 of 12 |
| Chain picture runs past a 1366 px page (277) | 153 of 174 rows | 0, easier in 10 of 10 |
| Reactome's internal id as a molecule's name (279) | 2 in 217 rows | 0 on replay; saved rows need a rerun |

## Tried and not merged

- **247, 266, 268**, main route through dashed steps: 247 read 7 better, 6 worse. A rule that only adds dashed steps to today's route (266) acts on 39 of 179 names, but only 23 of 48 added steps are right and 21 are wrong or of another pathway (268). The idea rests. Bridging a gap alone looked better (4 of 6 right, 0 wrong) but acts on 5 names.
- **248** join runs and **261** keep the fuller of two runs: both a no. In 9 of 9 rows with a large gap the gap was the same in both runs. Chance is not what keeps large gaps open.
- **249**, one provider for extraction: a no, answers differ as much.
- **260**, box molecule by nearest formula: 37 better, 27 worse. Error H8 stays open.
- **253 and 259 part 2**, what KEGG's map leaves out goes small: easier in 10 of 10 and 7 of 10, but 8 of 161 were real molecules. Code on `slim/fetch-j259` at c85de2ec. **265**, a third rule, failed its free check: it makes 104 of 153 side molecules big again. The idea rests.
- **263 and 264**, a part of an organelle in its organelle's band: 263 read easier in 7 of 10 but lost step numbers and enzyme names; 264 lost none but line crossings rose 16.2% (limit 14%). The idea rests. Code 62048f26 on `slim/fetch-j264`.

## Next

1. **270**, the number 1 left out of the map: a no by the letter of its marks (in 2 of 213 maps the panel under the map sits 24 px lower). A blind reading for information found it easier in 8 of 10, the old map in 0. Code acaee66d on `slim/fetch-j270`, needs Angad's word and a code review before any merge.
   **271**, the second idea round, is done (`next/RANK271.md`). 272, 273, 275, 276 and 277 are merged. Parked: **278** true words for a place (rank 3, wt253). 279 (internal ids as names) is merged. Parked: **280** a reply with broken letters is asked again (wt247). Next: rank 5 (colour on the chain picture, after 278); a second stored route is not marked on the map (11 of 106 maps); the renderer still prints "longest chain" on 4 of 213 maps (`render.py:2205`, not checked whether true); one shared function for "the part that is drawn" (`next/VERDICT275.md`, finding 2).
2. Nothing is left of the first five ideas of `next/RANK250.md`.
3. The lower ideas b3, b2 and c3 of `next/RANK250.md`. A dashed copy could also name the one confirmed copy (`next/VERDICT257.md`, finding 1): own marks and a new reading.
4. The chain picture's main line: row p_26 (phenylketonuria) follows the cofactor, because the stored main route is that one step (`route.py`). Goes with the follow-up of 247.
5. Gaps: no open idea closes one. A new one should start from the steps missing in both runs of job 261 (`next/RESULT261.md`), within the limits under "Never retry".

## Lessons of this session

- A check that uses the code's own helpers cannot see the code's fault (255: 0 false notes by the coder, 6 by the reviewer). Ask for a check that reads the finished file.
- Do not ask for "more than the old one" where the old one already scores full marks (252).
- Before a brief is sent, check that its rows exist and can be measured (261).

## Open with Angad

- May a step with no recorded place be drawn beside its neighbour, still labelled "place not stated"? Not built until he answers.
- When one reaction is recorded in both the stroma and the plastid: two boxes, as today, or one box with both places? It stays two while no job changes it.
- 270: may the number 1 be left out of the map, although the panel under the map moved 24 px in 2 of 213 maps? By its own marks it is a no. A blind reader found it easier in 8 of 10.
- 246, the sharper full-text test, stays off. Only 5 fair rows exist and it needs 8 to 12.
- "Unjoined" goes by shared molecule (236 steps). Kept unless he says otherwise.
- To clear by hand (`git worktree remove` is denied to Claude): under `C:/t`: frz-229b, frz-d6be, frz-227m, frz-241f, frz-ce76; under `C:/t/slimfetch`: wt227 to wt229, wt232, wt235 to wt245, wt247 to wt249, wt251, wt252.
  Keep frz-229a and frz-220m (saved runs of 261), frz-239a and frz-239g, wt253 (part 2), mrg (the merge tree) and the worktree of 257.
- The 14 empty plant pathways are not run again unless he says so.

## Never retry

Jobs a safety filter stopped: 128, 151, 152, 154, 173, 185, 147 (at its end), the check of why thin plant rows are thin, and the blind reading of the human rows of 226. No retry, no rewording, no other model, no other route.
Log: `docs/output_quality/FILTER_STOPS.md`. No new stop in this session.

## Tools

- `C:/t/slimfetch/OFFLIMITS.md` holds the off-limits paths, the stopped jobs and the working limits: append it to every new brief. `C:/t/slimfetch/run1.sh <job> <tree> <label> <script> [args]` is the bounded wrapper for scripts.
- Live batch: `bash C:/t/fast/par2.sh <list> <out> <worktree> <P>`; a rerun needs a new `llm` cache folder. Never commit PDFs or paper text: `C:/t/slimfetch/j240` holds much of it.
- Merge: `git merge-tree --write-tree`, `git commit-tree` with both parents, unit tests in the detached tree `C:/t/slimfetch/mrg`, then `git merge --ff-only`.
- At or near the 400 line limit: `run.py` 400, `overview.py` 392, `describe.py` 387, `drawing.py` 377.
- Small and open from before: list in the handoff of 3f0d60c0, item 4.
