# Handoff, 2026-12-26

Read `NOW.md` first (its job table is the full record, rows 1 to 82), then this. The handoff of Dec 24 is in git history.

## State

- `slim/loop` is pushed. Last code merge: `10db8913` (job 222), 684 unit tests pass on it. No job is open and no agent or run is left going.
- Weekly usage 19% on day 2 of 7, stop at 90%. Paid tests: up to about $0.15 each is approved; ask above that. Run a batch in two halves and
  read the real cost between: job 224 cost $0.198 on an estimate.
- Frozen tree with today's code: `C:/t/frz-222m`. `slim/fetch-j218` and `slim/fetch-j225` are not merged and must not be merged as they are.
- All labels are AI-made. No person has checked them.

## The target

A pathway with no large gap, connected, right, and clear enough for a person to follow. Not every reaction. Each gap gets a cause; only "nothing in
the literature" is allowed. Never a made-up step. A percentage always comes with its count. Paper-only steps stay dashed, no exemptions.

## Merged since the last long line of work

| Job | Merge | What changed |
|---|---|---|
| 215 | `136890ba` | the text tells the pathway's own main route, not the longest chain |
| 219 | `a99bf386` | a dashed step that is a solid step once more is folded into it |
| 220 | `1bb231c9` | a ChEBI entry with an open R group is a class and gives no identity to a real molecule |
| 222 | `10db8913` | a step backed by a database record carries that record's EC number: 50 of 51 changes right, 0 right numbers lost |

222 was run live on six rows before its last repair, and not again after it.

## Closed, with the reason

- **218**, class rule by one member: a live run turned three stated steps into dashed copies.
- **223 and 224**, rewriting the title: plain titles better in 4 of 7, the model's own titles better in 2 of 8 (mark 6). In the 5 mixed pairs the
  model's title brought 15 wrong or unjoined steps against 0 (first written as 17, a sum error).
- **225**, a second picture with the main route alone: 7 of 10 followed by eye, mark 8. See below.
- Counted and not built: rows 73, 76, 77, 78, 80 and 81 of `NOW.md`.

## Job 225, what the next session can use

- 7 of 10 overviews were followed and 3 of 10 full pictures. Routes up to 13 steps: 7 of 7. Routes of 20 or more: 0 of 3.
- That split was seen after the result. To use it, write a new brief first: for example an overview only up to a fixed route length, read on rows
  not read yet (11 of the 28 have a route of up to 13 steps). For longer routes the layout itself is the fault: bundled lines and tiny text.
- Also seen: a molecule drawn twice with nothing to say so, the straight line often leading to a by-product, a title cut off at the edge.
- One row took 26 s more, limit 20. The code review was stopped before a verdict, so the branch has had no review.
- Reading: `JOB225_READING.md`. Brief, report and pictures: `C:/t/slimfetch/j225/`. Branch `slim/fetch-j225`, on this machine only.

## Next, best first

1. Clear pictures: the new test above, or shorter lines in long routes.
2. In the full drawing, set paper-only dashed steps that join no solid step apart (to one side, or a list under it), by a general rule.
3. One molecule under two names splits a route (Chl a and chlorophyll a; NABQI and NAPQI).
4. Small: the 25 steps that differ both ways from their KEGG record are not read; up to 14 enzymes listed on one dashed step (g_21 r12); two boxes with
   one enzyme name (120 steps); a refused key at the last route question marks a finished run "incomplete"; A175, A176, A194.

## Open with Angad

Should big drawings leave out paper-only dashed steps that join no solid step? Another session passed on "Do what u think is best" and chose to keep
them. The question those words answered was not visible, so this is not recorded as Angad's ruling. The code keeps them today and nothing changed.

## Never retry

Jobs a safety filter stopped: 128, 151, 152, 154, 173, 185, 147 (at its end), and the check of why thin plant rows are thin. No retry, no rewording,
no other model. Angad does them by hand. Log: `docs/output_quality/FILTER_STOPS.md`; add a row when it happens. No new stop in this session.
154 is the biggest lever on gaps: 33 of the 76 real gaps of job 201.

## Tools

- Live batch: `bash C:/t/fast/par2.sh <list> <out> <worktree> <P>`. Replay of saved runs: `C:/t/slimfetch/on/part.sh`. Compare with a base replay of the
  same day.
- Counting scripts and blind-read makers: `C:/t/slimfetch/shape/`.
- Merge: `git merge-tree --write-tree`, `git commit-tree` with both parents, unit tests in a detached tree, then `git merge --ff-only`.
- `run.py` is at 400 lines, the limit.
