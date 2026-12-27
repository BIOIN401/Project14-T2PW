# Handoff, 2026-12-27

Read `NOW.md` first (its job table is the full record), then this. Earlier handoffs are in git history.

## State

- `slim/loop` is pushed. Last code merge is still `ef893d54` (job 235) unless row 94 of `NOW.md` says 236 is merged.
- Weekly usage 24% on day 3 of 7, stop at 90%. Paid tests up to about $0.15 each, cost read before EVERY pathway.
- Not merged and not to be merged as they are: `slim/fetch-j218`, `j225`, `j228`, `j229`, `j232`, `j238`, `j239`, `j241`.
- All labels are AI-made. No person has checked them.

## The target

A pathway with no large gap, connected, right, and clear enough for a person to follow. Judge by the largest gap and whether the reactions connect, not by known steps. Every gap gets a cause. Never a made-up step.
Paper-only steps stay dashed, no exemptions.

## Jobs of Dec 26 and 27

- **236**, list of the unjoined dashed steps under an unchanged map (Angad's choice). Map byte for byte the same on 78 rows. Reading 1 missed by one row (11 of 12, mark 12). Review: approve once the note is reworded.
  A repair round is in `C:/t/slimfetch/j236/JOB.md`, at the end. Then: a new blind reader on `C:/t/slimfetch/j236/png2` (same questions as `C:/t/slimfetch/read236/ANSWERS.md`), a short review of the repair, merge only if both pass.
  A second miss settles this form as "no": tell Angad, do not try a third.
- **237**, where right papers are lost: 17 of 28 matched by no query, 11 buried, 0 refused. **238**, search the model's other names: 4 of 20 papers on the subject, dropped.
- **239**, hand the run a right paper: 2 better, 1 worse, 7 the same. Search words are closed. Nine of ten papers were abstracts, so full texts are not tested.
- **241**, four of those papers in full: 1 better, 1 worse, 2 the same. Not decided: two runs on the same abstract differ as much. Two of the four rows had no room to improve.

## Next

1. Finish 236. The repair is built on `slim/fetch-j236`, head `04c0769b` (pushed): 708 unit tests, map byte for byte the same, 0 bad. Three steps are left: a fresh blind reader on `C:/t/slimfetch/read236b/TASK.md` (it holds the
   whole task; marks: told in 12 of 12, found in at least 11 of 12, 0 joined by a drawn line through a main molecule); a short Opus review of `67f1b94f..04c0769b` against the repair round in `C:/t/slimfetch/j236/JOB.md` and the
   condition in `C:/t/slimfetch/j236rev/VERDICT.md`; then merge if both pass. The new "joined only through steps that are not drawn" line is not written on a map that has no list (pb36_12, set32_s_glutathione): accepted.
2. Job 241 is done, not decided (`next/VERDICT241.md`). Angad decides: a new test that can answer (only rows whose paper names the gap steps, three draws a side, a new reply cache for each draw), or leave full texts.
   For any new pair: the shared reply cache replays old answers, so a rerun needs a new `llm` cache folder. `--pdf` skips the name search and the database frame. Never commit the PDFs or their text.
3. Job 240, free stand-ins for closed papers: brief ready, marks fixed, not started: `C:/t/slimfetch/j240/JOB.md`. Its start was tied to a clear lead from 241, which did not come: Angad decides.
4. Small, open: 25 steps that differ both ways from their KEGG record; two boxes with one enzyme name (120 steps); a refused key at the last route question marks a finished run "incomplete"; A175, A176, A194;
   a paper's wrong dashed step can block a KEGG frame step (one case, `next/VERDICT239.md`); two solid steps carry the record of another reaction (r21 r14, r19 r15, same file).
   a PDF can read with its spaces lost (`pdfplumber` is not installed, `pypdf` is used; r26 of job 241, not noted by the run); the gap ruler misses a step whose record has HCO3- where the list has CO2.

## Open with Angad

- "Unjoined" goes by shared molecule (236 steps). Going by drawn line would list 627. Kept as it is unless he says otherwise.
- To clear by hand (`git worktree remove` is denied to Claude): frz-229a, frz-229b, frz-d6be, frz-227m, wt227, wt228, wt229, wt232, wt235, wt237, wt238, wt239, and wt236 once merged. From job 241: frz-241f, wt241. Keep frz-239a and frz-239g until item 2 is decided.
- The 14 empty plant pathways are not run again unless he says so.

## Never retry

Jobs a safety filter stopped: 128, 151, 152, 154, 173, 185, 147 (at its end), the check of why thin plant rows are thin, and the blind reading of the human rows of 226. No retry, no rewording, no other model, no other route.
Log: `docs/output_quality/FILTER_STOPS.md`. No new stop in this session.

## Tools

- Live batch: `bash C:/t/fast/par2.sh <list> <out> <worktree> <P>`. Replay of saved runs: `C:/t/slimfetch/on/part.sh`. Compare with a base replay of the same day.
- Merge: `git merge-tree --write-tree`, `git commit-tree` with both parents, unit tests in a detached tree, then `git merge --ff-only`.
- `run.py` is at 400 lines, the limit.
