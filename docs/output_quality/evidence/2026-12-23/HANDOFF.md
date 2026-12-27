# Handoff, 2026-12-27

Read `NOW.md` first (its job table is the full record), then this. Earlier handoffs are in git history.

## State

- `slim/loop` is pushed. Last code merge is still `ef893d54` (job 235) unless row 94 of `NOW.md` says 236 is merged.
- Weekly usage 24% on day 3 of 7, stop at 90%. Paid tests up to about $0.15 each, cost read before EVERY pathway.
- Not merged and not to be merged as they are: `slim/fetch-j218`, `j225`, `j228`, `j229`, `j232`, `j238`, `j239`.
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

## Next

1. Finish 236 as above.
2. The four PDFs. Angad asked another session to download them in his own browser. Do not fetch them or work around the publisher's block. They are to land in `C:/t/slimfetch/j239/pdf/`: 10601204 (r12, the useful one), 15901686 (r10),
   26023160 (r11), 8962082 (r26). Check they are there, and that each is the right paper, first. Then rerun those rows of job 239 with the full text against `C:/t/frz-239a`, both sides the same day.
   Trap: `--pdf` ties a PMID and so skips the name search and the database frame, which makes the pair unfair. The test tree has to hand the PDF text to the paper the same way 3d6d216a hands over the PMID.
   Fix the mark before the run. Four rows can show a lead, not prove one.
3. Job 240, free stand-ins for closed papers: brief ready, marks fixed, not started: `C:/t/slimfetch/j240/JOB.md`.
4. Small, open: 25 steps that differ both ways from their KEGG record; two boxes with one enzyme name (120 steps); a refused key at the last route question marks a finished run "incomplete"; A175, A176, A194;
   a paper's wrong dashed step can block a KEGG frame step (one case, `next/VERDICT239.md`); two solid steps carry the record of another reaction (r21 r14, r19 r15, same file).

## Open with Angad

- "Unjoined" goes by shared molecule (236 steps). Going by drawn line would list 627. Kept as it is unless he says otherwise.
- To clear by hand (`git worktree remove` is denied to Claude): frz-229a, frz-229b, frz-d6be, frz-227m, frz-239g, wt227, wt228, wt229, wt232, wt235, wt237, wt238, wt239, and wt236 once merged. Keep frz-239a for item 2.
- The 14 empty plant pathways are not run again unless he says so.

## Never retry

Jobs a safety filter stopped: 128, 151, 152, 154, 173, 185, 147 (at its end), the check of why thin plant rows are thin, and the blind reading of the human rows of 226. No retry, no rewording, no other model, no other route.
Log: `docs/output_quality/FILTER_STOPS.md`. No new stop in this session.

## Tools

- Live batch: `bash C:/t/fast/par2.sh <list> <out> <worktree> <P>`. Replay of saved runs: `C:/t/slimfetch/on/part.sh`. Compare with a base replay of the same day.
- Merge: `git merge-tree --write-tree`, `git commit-tree` with both parents, unit tests in a detached tree, then `git merge --ff-only`.
- `run.py` is at 400 lines, the limit.
