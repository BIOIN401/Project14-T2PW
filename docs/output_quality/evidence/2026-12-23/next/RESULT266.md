# Job 266: stopped at step 1. 9 unjudged names, 12 needed. No product code, no commit.

Branch slim/fetch-j266 is at 814b8215, unchanged. No labels made or read by me.

## The rule as counted (written in `rule.py` before the first count)
- Repeat test: a dashed step, read the way the route would use it, repeats a confirmed step when they share a main molecule on
  the same side (taken with taken, or made with made). A confirmed route step is read as the route reads it; one off the route
  that runs both ways is read both ways.
- A ring is left alone. Bridge: from the finish of the first route, the shortest dashed chain to the second route's start or to
  one confirmed step off the route. Two answers of that length: none. Extend: each end grows while exactly one dashed step fits
  and adds a molecule the route lacks. A title-molecule end neither grows nor goes on.
- No gap is ever made or told under this rule.

## Batches
`plant/p3` (100), `j220_new` (5), `j239/given` (10), `j239/base` (10), `live220` (3), `j222/rn2` (6), `j228/sc/new` (55),
`j229/sc/after` (14), `j229/sc/base` (14). Each path checked by `guard.py` before opening (p_19 and the like refused; none present
was refused). 179 pathway names.
103 files had no stored route (100 of them p3). 48 that could count (dashed core step, a confirmed step, name not on a judged list)
were asked today's question through `route.choose`: 48 live calls, $0.0031, 44 model answers, 4 fell back to the longest chain.

## Count
- Rule acts on 39 names: extend 34, bridge 5; 63 dashed steps added. 26 of them are on a reader list by name.
  Names with no stored route that were already judged were not asked, so 39 is short of the true total.
- The other 13 are all p3 rows. 4 of them are judged under their row id, which a name search does not see:

| row | name | judged by |
|---|---|---|
| g_29 | Benzyl alcohol biosynthesis | job 215 key reader (`j215/key/KEY.md`, read, no key) |
| g_95 | Allantoic acid biosynthesis | step label in 230, picture reading 232 (p09), 236b |
| g_30 | 2-Methyl-1-propanol biosynthesis | picture reading 232b (p03) |
| g_94 | Selenomethionine biosynthesis | picture reading 236b |

- **Unjudged: 9** (bridge 1: g_38; extend 8: g_26, g_33, g_93, g_42, g_71, g_73, g_100, g_10).
- If only route judgements counted (picture readings left out), it would be 11 or 12. The brief says "no reader or labeller".
- With job 247's own exclusion method (name lists only) it reads 13. That method misses readings keyed by row id.

## The 30 rows of 247
- 12: stays as today.
- 03: does not stay as today. No confirmed step leaves or moves, but dashed r3 is added in front.
- 17: extended (bridge r54, r53, then confirmed r18).
- 28: not extended. r1 makes "a medium-chain (2E)-enoyl-CoA", r2 takes "a (2E)-enoyl-CoA": two compounds in the file, so no join.
- Also extended: 07, 21 (r9, r10, which the 247 reviewer labelled wrong, bacterial), 27.

## Seen on the way
- Today's `ways` in this job had to use bool(reversible): some saved steps have reversible = null.

## Scripts (C:/t/slimfetch/j266)
`guard.py`, `rule.py`, `count.py` (`all.json`, `pick.json`, `names.json`), `pre.py` (`ask.json`), `ask.py` (`asked.json`,
`spent.json`, `llm/`), `names2.py`, `names3.py`, `why.py`. Wrapper reports in `wrap/`.
