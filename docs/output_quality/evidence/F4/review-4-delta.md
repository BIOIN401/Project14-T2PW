VERDICT: APPROVE
Reviewed: oq/F4-input-types a09258f9..39462129 (code 354f1673), delta review 4

"Probed" means run with the web test client through bounded_run, resubmitting each returned page with the fields a browser
would send. No pytest, server, network or LLM; 0 surviving processes. `.env` was not opened.

## Findings (most severe first)

1. [should-fix, not blocking] `src/t2pw/web/app.py:346,354`: a tick on "Run without the files" survives files being attached
   again. Probed: refused form, visitor ticks the box AND attaches `new.pdf`, another typo: 400 with the notice for
   `new.pdf` and the box still ticked. Typo fixed, file box empty: 303, a job with 0 files. The page does show the notice, but
   the new guard is off for a file the tick was never meant for. Fix: `no_files_ok = bool(form.get("no_files_ok")) and not all_files`.
2. [nit] `app.py:344`: attaching only some of the lost files ends the notice for the others. Probed: lost a.pdf and b.pdf, only
   a.pdf attached: queued with 1 file; with a typo, the next notice names a.pdf only. The page before named both.
3. [nit] `app.py:263`: the carried names are cut at 500 characters with no "and more". Probed: ten long names (778
   characters) show 10 names on the first refusal and 6 plus a cut seventh on the second. Ten names of 80 need about 820.
4. [nit] `app.py:350`: with the box ticked and another error, the page still says "Choose them again before you submit".
5. [nit] `docs/output_quality/results/F4.md:104`: "Next" still says "Re-review of 4986ff2a".

## The five questions

1. Closed. Probed: PDF + typo, second typo, typo + bad email, then everything right but no file: all four give 400 with the line
   and both names, nothing queued. Attaching again gives 303 with 2 files; ticking gives 303 with 0. The chain also holds after
   429, queue full (503), a damaged PDF, and a file in row 3 whose row is then empty. The line, the hidden field and the box are
   absent on the first visit and through two refusals with no file.
2. Yes, the text is user-supplied twice: the file names (reduced to `[\w .()-]` by `sanitize_display_name`) and the returned
   hidden field, which is NOT sanitised again, only cut and stripped of CR/LF. It is escaped in all three places (list item,
   hidden `value`, checkbox hint; autoescape on, no `safe` filter). Probed: script, quotes, closing tags, `{{7*7}}`, `<!--`, NUL,
   right-to-left mark, entities and 5,000 characters: the page has exactly the same tags and attributes as with a harmless
   name, and the value comes back unchanged on the next round. A hand-made form can put any words in the notice, but only on the
   sender's own page: nothing is stored and cross-site posts are refused before the form is read. A field sent as an upload
   is ignored.
3. True. The limit is 1,000,000 characters over all text files of the submission, all rows (`limits.py:78,284-288`,
   `app.py:337`, and again in `save_uploads`). Probed: 1,000,000 in one file and 500,000 + 500,000 in two rows are accepted;
   one more character is refused in both. Form hint and help page both say "together" / "in all per submission".
4. Honestly marked as open. `results/F4.md:118-124` says "It has never run", why, and that one job must be watched past its first
   LLM call before anyone relies on 8811; lines 26 and 96 agree. The old "copy by hand" advice is withdrawn. Missing there: review
   3's open point that T2PW_* values in that file could replace those of `start8811.sh`. Should-fix 2 itself therefore
   stays open.
5. Yes, red. I replayed the new test's refusal steps as a script on both trees: on a09258f9 no hidden field, no second
   notice, and the third submit is queued (303); on the head all three hold (400, nothing queued). No test covers the wording
   change or finding 1.

## Not checked

Real browser, server, live job, SMOKE, golden suites. OQ-F4-d (371 passed, 0 survivors) was read from the committed log, not rerun.
