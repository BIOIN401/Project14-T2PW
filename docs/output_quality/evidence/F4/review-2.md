VERDICT: CHANGES
Reviewed: oq/F4-input-types b29d488c..1acbf214 (code 4986ff2a), round 2

Every blocking and should-fix item of review 1 is fixed, checked by probe. One new blocking finding: a defect this
branch introduced in its first commit and that review 1 missed. The fix is a few lines. Items marked "probed" were run
with the web test client (`probe.py`, `probe2.py`, `probe3.py` in `C:/t/vis-runs/scratch/oq/review-F4-2/`; no server,
no network, no LLM, 0 surviving processes).

## Findings (most severe first)

1. [blocking] `web/app.py:346-349` (`again`), `:277` and `templates/submit.html:22`: an uploaded paper is lost without a
   message when the form is shown again, and the next submit is now accepted without it (brief item 6).
   - A browser always empties the file box when the page comes back. Nothing on the refused page says that files were
     attached or lost. The only sign is the last sentence of the standing hint under the field, which is also there on
     the first visit.
   - Failure scenario (probed on the base and on this branch): name "glycolysis", organism "Homo sapienz",
     `my_unpublished_paper.pdf`. The first submit gives 400 for the organism, and the page does not name the file. The
     visitor fixes the organism and submits again.
     Base b29d488c: 400 "Choose at least one PDF file."
     F4: 303, a job with no files. That is a name-only request, so T2PW searches the literature and builds the pathway
     from somebody else's paper. With text or PubMed IDs also filled in, the run silently uses only those.
   - The base was safe because the "PDF files" mode required a file. Removing the modes removed that check.
   - Every path through `again` has this: any field error, 429, a refused upload, and 503 queue full.
   - Fix: in `again`, when `all_files` is not empty, add a line to `problems` that names the files, for example: "Your
     files were not kept. Choose them again before you submit: my_unpublished_paper.pdf." Use the sanitised names.
     Test: upload plus a bad organism gives 400 with that line and the file name; no such line when no file was sent.

2. [should-fix] `web/limits.py:78,395`: the 1,000,000-character cap is per file, with no cap on the submission. Probed: ten
   files of 1,000,000 characters in one row are accepted (303, 9,999,990 characters reach the reader). Measured with the
   real splitter on study-paper text: 1,000,000 characters = 17 chunks, 10,000,000 = 165 chunks, times 3 draws on the
   deployed setting. One anonymous upload can therefore still hold the worker until the 90-minute stop, which is what the
   cap was meant to prevent (review 1, finding 4). Pasted text and PubMed IDs are both capped per submission. Fix: apply
   the cap to the sum of the text files, or have the product owner accept the number knowingly.

3. [nit] `web/app.py:406`: the file is now read whole, but only its first 8192 bytes are checked for NUL. A `.txt` with a NUL
   later is refused by `save_upload` after the rate limit, so it costs a daily slot (probed: next valid submit gives 429).
   Drop the `[:8192]`.
4. [nit] `web/limits.py:75-77`: the comment is partly wrong. The 1 MiB form-part size does not apply to files, and 1,000,000
   characters can be more than 1 MiB (probed: a 1,998,000-byte Greek file is accepted). "~15 long papers" is the high
   end: the study papers are 64,000 to 132,000 characters, so 8 to 15. The number itself is sound.
5. [nit] `web/app.py:177`: the new 400 text is used for every 400 on the site. `vision/web_routes.py:72,146` raise 400 for a bad
   `?scope=` or format on a result link, and that page now talks about pasted text. Use it only for POST requests.
6. [nit] `results/F4.md`: says 37 cases in the new test file; there are 39.

## Review 1 items, each probed

- Over-long paste: 200,000 characters accepted unchanged. 200,001, 250,000 and 2,000,000 give 400 with the limit named, the
  box holds the exact full text, and sending it back unchanged is refused again. Same on /search and /search/run. The
  search box has no `maxlength`. Greek, Chinese and emoji text behaves the same.
- PubMed IDs: 2,073 characters on /submit and 4,503 on /search/run are refused and shown back whole; resubmit on /submit
  refuses again. 21 IDs are refused with the count.
- File names of 120 characters: `.txt`, `.TXT` and `.md` are accepted and read as text; a real `.pdf` is accepted; `.exe`,
  `.docx`, `.markdown`, no extension and a fake `.pdf` are refused with the accepted types named. Lengths 79, 80, 81, a
  double extension, a non-Latin name and a path in the name all keep the right type.
- Text over 1,000,000 characters: refused before the rate slot, in UTF-8 and Windows-1252; exactly 1,000,000 accepted.
- Large pastes: 1 MiB + 10 and 8 MiB - 10 bytes get the length message on all three forms and keep the other fields. Over
  8 MiB the error page names the limit, and the form is lost. 8 MiB is enough: the largest allowed paste takes 2.4 MB
  even when percent-encoded, and the 61 MB body cap still holds.
- CRLF becomes LF in pasted text, search text and text files, and no longer counts twice (a paste of 201,998 characters
  with CRLF is accepted). The pipeline input has no doubled line breaks.
- PMCID and DOI: both forms point to the home-page search box. A box with only separators is refused.
- Search outage: "a network service could not be reached. This is usually temporary", with the attempts. A paper without
  open full text still gets "Fix or remove that input".
- Help, examples, result line and organism hint are corrected; pages render with 200.

## Checked and found sound

- The five input types, sent as a browser sends them (all rows, empty file parts), from form to `driver_bridge._paper`
  with PubMed and the name search stubbed: name only calls the search for 1 paper with no organism; paste, PubMed IDs,
  upload (.txt and .md) and the mix each give one paper text with every part, in order.
- HTML escaping: script, image and `</textarea>` payloads in every field, in the over-long text, in the file name and on
  the job pages came back escaped.
- The new tests test something: the new test file run against the source before the fixes (874872c6, through the queue)
  gives 29 passed, 10 failed, and the 10 are exactly the new cases.
- Edited tests: three assertions, all listed in the RESULT, all following from the brief. The old assertion "Choose at
  least one PDF file." had no test, so finding 1 broke nothing visible.
- OQ-F4-b: 366 passed, pinned to `C:/t/oq/F4`, 0 surviving processes. The committed log equals the original.
- Boundary: only `web/`, `service/inputs.py`, tests and docs. No golden-seam file, secret, cache, dependency or new
  network or LLM call.

## Not checked

- No real browser, server or live run. That a browser empties a file box on a re-shown page is standard behaviour, not
  observed here.
- SMOKE and the golden suites were not run on this head.
- Real PubMed fetch, name search, and PDF text extraction: stubbed or not exercised. The one real PDF was a blank page
  and was only checked as accepted.
