# Handoff, 2026-12-27

Read `NOW.md` first (its job table is the full record), then this. Earlier handoffs are in git history.

## State

- `slim/loop` is pushed. Last code merge is `800d2417` (job 236).
- Weekly usage 38% on day 3 of 7, stop at 90%. Paid tests up to about $0.15 each, cost read before EVERY pathway.
- Not merged and not to be merged as they are: `slim/fetch-j218`, `j225`, `j228`, `j229`, `j232`, `j238`, `j239`, `j241`.
- All labels are AI-made. No person has checked them.

## The target

A pathway with no large gap, connected, right, and clear enough for a person to follow. Judge by the largest gap and whether the reactions connect, not by known steps. Every gap gets a cause. Never a made-up step.
Paper-only steps stay dashed, no exemptions.

## Jobs of Dec 26 and 27

- **236**, list of the unjoined dashed steps under an unchanged map: merged, both checks passed. **242**, ruler fix: not merged by its mark.
- **237**, where right papers are lost: 17 of 28 matched by no query, 11 buried, 0 refused. **238**, search the model's other names: 4 of 20 papers on the subject, dropped.
- **239**, hand the run a right paper: 2 better, 1 worse, 7 the same. Search words are closed. Nine of ten papers were abstracts, so full texts are not tested.
- **241**, four of those papers in full: 1 better, 1 worse, 2 the same. Not decided: two runs on the same abstract differ as much. Two of the four rows had no room to improve.
- **243**, two equal runs differ because the model answers the same prompt differently. Pinning a provider or a seed helps too little (69% to 45% and 41%, mark 34%). One run a side settles nothing: see row 101 of `NOW.md` for the draws a test needs.
- **244**, main route: no one cause to repair. **245**, a place taken from a neighbour: marks not met, no third test. **240**, free stand-ins for closed papers: a no.

## Next

1. The five jobs Angad approved on 2026-12-26 are done but for the last. 246, the sharper full-text test, is not written: only 5 fair rows exist and it needs 8 to 12. Angad decides whether to drop it, run it small, or get more papers.
2. Angad decides: may the main route run through a dashed step, marked as not confirmed (row 102)? If yes, a new job with its own marks on rows not used by 244.
3. For every new brief: name `C:/t/fast/j226`, `C:/t/slimfetch/j226`, read10, new30 and the hold rows as off limits BY PATH, before a file is opened (two wide scans read j226 files). A rerun needs a new `llm` cache folder, else it replays old answers.
   `--pdf` skips the name search and the database frame. Never commit PDFs or paper text: `C:/t/slimfetch/j240` holds much of it.
4. Small, open: 25 steps that differ both ways from their KEGG record; two boxes with one enzyme name (120 steps); a refused key at the last route question marks a finished run "incomplete"; A175, A176, A194;
   a paper's wrong dashed step can block a KEGG frame step (one case, `next/VERDICT239.md`); two solid steps carry the record of another reaction (r21 r14, r19 r15, same file).
   a PDF can read with its spaces lost (`pdfplumber` is not installed, `pypdf` is used; r26 of job 241, not noted by the run); the gap ruler misses a step whose record has HCO3- where the list has CO2.

## Open with Angad

- "Unjoined" goes by shared molecule (236 steps). Going by drawn line would list 627. Kept as it is unless he says otherwise.
- To clear by hand (`git worktree remove` is denied to Claude): frz-229a, frz-229b, frz-d6be, frz-227m, wt227, wt228, wt229, wt232, wt235, wt237, wt238, wt239, wt236, wt240 to wt245, frz-241f. Keep frz-239a and frz-239g until item 1 is decided.
- The 14 empty plant pathways are not run again unless he says so.

## Never retry

Jobs a safety filter stopped: 128, 151, 152, 154, 173, 185, 147 (at its end), the check of why thin plant rows are thin, and the blind reading of the human rows of 226. No retry, no rewording, no other model, no other route.
Log: `docs/output_quality/FILTER_STOPS.md`. No new stop in this session.

## Tools

- Live batch: `bash C:/t/fast/par2.sh <list> <out> <worktree> <P>`. Replay of saved runs: `C:/t/slimfetch/on/part.sh`. Compare with a base replay of the same day.
- Merge: `git merge-tree --write-tree`, `git commit-tree` with both parents, unit tests in a detached tree, then `git merge --ff-only`.
- `run.py` is at 400 lines, the limit.
