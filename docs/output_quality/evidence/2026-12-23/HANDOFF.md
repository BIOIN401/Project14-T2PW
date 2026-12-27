# Handoff, 2026-12-26, evening

Read `NOW.md` first (its job table is the full record, rows 1 to 93), then this. Earlier handoffs are in git history.

## State

- `slim/loop` is pushed. Last code merge: `ef893d54` (job 235), 696 unit tests pass on it. No agent or run is left going.
- Weekly usage 22% on day 3 of 7, stop at 90%. Paid tests up to about $0.15 each. Read the cost before EVERY row: job 233 went to $0.22 because it was read at half.
- Frozen tree with today's code: `C:/t/frz-235m`. Not merged and not to be merged as they are: `slim/fetch-j218`, `j225`, `j228`, `j229`, `j232`.
- All labels are AI-made. No person has checked them.

## The target

A pathway with no large gap, connected, right, and clear enough for a person to follow. Not every reaction. Each gap gets a cause; only "nothing in
the literature" is allowed. Never a made-up step. A percentage always comes with its count. Paper-only steps stay dashed, no exemptions.

## Merged on Dec 26

| Job | Merge | What changed |
|---|---|---|
| 227 | `4dac77a0` | a big pathway also gets `overview.svg`: its main route as a plain chain that wraps. A blind reader followed 10 of 10 |
| 235 | `ef893d54` | a row whose paper steps are all dashed keeps its confirmed database steps: 2 of 877 saved runs, 9 steps back, 0 lost. No live run yet |

## Closed on Dec 26, with the reason

- **226**, 30 new names, old code against new: 20 labelled rows, 1 better, 1 worse, 1 mixed, 17 the same. The human group has counts only: a safety filter stopped its reader. `NEW30.md`. Never tune on these rows.
- **228**, one molecule under two names: joins no broken route. **229**, loose title words: 6 right steps gained, 6 lost. **230**, no test tells loose steps apart.
- **232**, unjoined dashed steps in a block: the reading mark was missed twice. **233**, search twice: about 4 right steps more over five rows for double the money.
- **234**, raise the 46 database steps the link rule dashes: only 10 are right. The link rule stands.

## Next

1. Job 232 waits on Angad (below).
2. Nothing large is set up. The counts keep pointing at the same place: rows with no paper, or a paper off the subject. Two tries at wider search words failed (162, 229).
3. Small: routes that stop at the carrier-bound acid (g_14, g_17, g_4); the open small items: 25 steps that differ both ways from their KEGG record, up to 14 enzymes on one dashed step (g_21 r12), two
   boxes with one enzyme name (120 steps), a refused key at the last route question marks a finished run "incomplete", A175, A176, A194.
4. Compare steps between runs with protons left out and ammonia the same as ammonium (job 233).

## Open with Angad

- Job 232: keep the drawing as it is, try a lighter form (the map stays as it is, with a list of the unjoined steps under it), or merge what is built although it missed the mark.
- May about 14 rows that ended empty be run again, cap $0.15? Nearly all are thin plant rows, close to a check a safety filter stopped, so it was not started.
- To clear by hand (`git worktree remove` is denied to Claude): frz-229a, frz-229b, frz-d6be, frz-227m, wt227, wt228, wt229, wt235, and wt232 once 232 is decided.

## Never retry

Jobs a safety filter stopped: 128, 151, 152, 154, 173, 185, 147 (at its end), the check of why thin plant rows are thin, and the blind reading of the human rows of 226. No retry, no rewording,
no other model. Angad does them by hand. Log: `docs/output_quality/FILTER_STOPS.md`; add a row when it happens. New on Dec 26: the human rows of 226.
154 is the biggest lever on gaps: 33 of the 76 real gaps of job 201.

## Tools

- Live batch: `bash C:/t/fast/par2.sh <list> <out> <worktree> <P>`. Replay of saved runs: `C:/t/slimfetch/on/part.sh`. Compare with a base replay of the
  same day.
- Counting scripts and blind-read makers: `C:/t/slimfetch/shape/`.
- Merge: `git merge-tree --write-tree`, `git commit-tree` with both parents, unit tests in a detached tree, then `git merge --ff-only`.
- `run.py` is at 400 lines, the limit.
