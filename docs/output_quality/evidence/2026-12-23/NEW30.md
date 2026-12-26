# Job 226: 30 pathways never used before, old code against new

Run 2026-12-26. Old `3b8e7248`, new `10db8913` (same code as `slim/loop` that day). Same model. List, seed and marks written before any run (`next/`).
All labels are AI-made, one blind Opus reader per group, one pass. No person has checked them.

## Answer
The changes of Dec 24 to 26 do not show on new pathways. On the 20 rows that were labelled: 1 better, 1 worse, 1 mixed, 17 the same. By the mark ("as many or more worse than
better") that is a no. The mark was set for 30 rows. The human group has no labels, because a safety filter stopped its reader (`FILTER_STOPS.md`), so the full test cannot be closed;
its counts are nearly the same on both sides.

| | Plant old | Plant new | Animal old | Animal new | Human old | Human new |
|---|---|---|---|---|---|---|
| Largest gap, summed over 10 rows | 50 | 50 | 48 | 48 | not read | not read |
| Separate pieces | 12 | 11 | 9 | 9 | 4 | 4 |
| Solid steps | 101 | 100 | 21 | 33 | 12 | 11 |
| Solid steps with no place | 19 | 25 | 14 | 24 | 5 | 4 |
| Rows with no paper | 9 | 8 | 10 | 9 | 6 | 6 |
| Rows with no solid step | 1 | 1 | 2 | 2 | 6 | 6 |
| Labelled: right | 38 | 39 | 21 | 22 | | |
| Labelled: real, other pathway, joined | 5 | 4 | 0 | 2 | | |
| Labelled: real, other pathway, not joined | 22 | 21 | 0 | 0 | | |
| Labelled: repeat | 0 | 1 | 0 | 8 | | |
| Labelled: wrong | 1 | 0 | 0 | 1 | | |

Labels are of up to 12 drawn steps a row, 68 plant and 35 animal, not of every step. A step both versions hold counts for both.
The main route is right in 7 of 20 on both versions, partly right in 8, none in 5.

## How much chance moves it
Six rows (two a group, by seed) run once more with an empty model cache. Solid steps, first run to second: old 10 to 26, new 11 to 17.
a03 and p03 built nothing in the first run and finished in the second, on both versions. The first run of the two versions shared the model cache, so one bad reply failed both.
The old against new difference over all 30 rows (134 to 144) is smaller than that, and 11 of it is one row, a10, of which 8 are repeats.

## What the rows show, both versions alike
1. 23 of 30 rows on the new code used no paper. The title is asked as one exact phrase. Job 229 tests a fix on older rows.
2. Loose steps of another pathway: 21 of 65 labelled plant steps, in rows p01, p05 and p10. In p10 all 12 drawn steps are of another pathway and no reference step is solid.
3. Four of 30 names ended with no pathway at all. For the two that were repeated, it was chance.
4. a10: one reaction told by many Rhea records at different levels of detail stands as many solid steps.
None of these was changed because of these rows. Each must first be counted on older rows.

## Faults of the test
- p01 missed the same ChEBI answer on both sides, so it is fair. Old h02 and new a10 were rerun, by the rule, because only one side missed ChEBI. New p10 missed a lookup again in its rerun:
  reported apart, and it is "same" either way.
- `description.md` exists for one version only, so a reader could have linked the sides. Both say they did not use it. It should have been left out.
- The plant reader opened all step lists at the start and not row by row.
- Cost: $0.30 of the $1 allowed, repeats and reruns included.
