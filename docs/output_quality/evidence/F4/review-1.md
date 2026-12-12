VERDICT: CHANGES
Reviewed: oq/F4-input-types b29d488c..874872c6 (code 62b15311)

All five input types reach one `PathwayRequest` and the pipeline input correctly. Two required behaviours still fail
for a real visitor. Both fixes are small. Items marked "probed" were run against the branch with the web test client
(scripts `probe.py` and `probe2.py` in `C:/t/vis-runs/scratch/oq/review-F4/`; no server, no network, no LLM).

## Findings (most severe first)

1. [blocking] `web/app.py:250,272-274`, `web/templates/submit.html:34`, `web/search_routes.py:207`: an over-long paste
   still loses its end without a word (brief item 2: "a visible error, never a silent cut"; the form hint says
   "Longer text is refused, never cut").
   - /submit (probed): a 250,014-character paste ending in TAILMARK gives the 400 message, but the form comes back
     holding only the first 200,001 characters. The message says to paste only the relevant sections. The visitor deletes
     a few words and submits again: accepted (303), and the stored text has no TAILMARK. The run reads a cut paper.
     The PubMed ID box does the same at 2,001 characters: 230 IDs came back with the last one cut to `300`, which is
     itself a valid-looking ID.
   - Search box (by reading): its textarea has `maxlength` 200000, so the browser cuts the paste before the server sees
     it. The new server-side check cannot detect that. The new test posts directly, so it does not show this.
     When more than the limit does arrive, the prefilled form is cut too (probed).
   - Fix: redisplay the full submitted value (keep the cut copy for checks only) in /submit and /search, and drop
     `maxlength` from the search textarea. Test: over-long paste, then the returned textarea still holds the last word.

2. [blocking] `web/limits.py:325-329,344-345`, `web/app.py:387-388`: a `.txt` or `.md` file whose name is longer than 80
   characters is refused as "not a PDF file". The type is decided on the display name after it is cut to 80 characters,
   which removes the extension. Probed: a 97-character name ending `_full_text.txt` gives 400 "... is not a PDF file."
   Files named after a paper title are often this long, and the message does not tell the visitor what to change.
   - Fix: decide text or PDF on the raw client file name in both places (or keep the extension when cutting).
     Test: a name over 80 characters ending `.txt`.

3. [should-fix] `web/app.py:462`, `web/search_routes.py` `search_post` and `run_post`: a paste over 1 MiB never reaches
   the length check. Starlette's form parser refuses the part first. Probed on /submit and /search: the page says
   "Something went wrong. The request could not be completed." with no reason, and the whole form is lost.
   - Fix: pass a larger `max_part_size` to `request.form()` (the body is already capped at 61 MB), or turn that error
     into the text-limit message.

4. [should-fix] `web/limits.py:345,377`: text uploads are bounded only by bytes. Probed: a 19 MB `.txt` is accepted and
   gives 19.9 million characters, 100 times the paste limit and with no counterpart to the 80-page PDF cap ("Pages drive
   OCR and LLM cost"). At 10,000 words per chunk that is roughly 470 chunks, times 3 draws on the deployed setting: one
   anonymous upload can spend the LLM budget and hold the single worker until the 90-minute stop. The brief asked for
   the PDF size limits, so this follows the brief; the brief's author should choose a character cap before the site is
   public.

5. [should-fix] `web/views.py:177-179`: the new "an input could not be used" text also covers outages, because
   `driver_bridge.py:169,186` uses the same code with kind `network`. Probed, name-only request with the search service
   down: "... could not search for papers right now; please try again later or upload a PDF. Fix or remove that input and
   submit again." Nothing is wrong with the input. Before this change the page said the problem was usually temporary
   and gave the number of attempts. Fix: leave out the last sentence (or keep the old text) when the kind is `network`.

6. [should-fix] `driver_bridge.py:148` with the new `/submit` text field and `inputs.py:293-306`: on Windows every line
   break in pasted text (browsers send CRLF) and in a CRLF `.txt` becomes a blank line. Probed:
   `Results\r\nHexokinase acts.` reaches the pipeline as `Results\n\nHexokinase acts.`. The bridge rule is old and
   deliberate for batch parity, but this branch sends two new inputs through it. CRLF also counts as two characters
   toward the 200,000 limit. No wrong pathway was shown from this: section and sentence splitting tolerate it.
   Fix: turn CRLF into LF where the form text and the text file are read.

7. [should-fix] `web/templates/help.html:7-14`, `examples.html:13`: still "Three ways to start", "Give a name and an
   organism", and PDF only. Pasted text, text files, mixes and the optional organism are missing, so Help contradicts
   the form.

8. [should-fix] `web/app.py:299`: a PMCID or DOI on /submit gives "These are not PubMed IDs (digits only): PMC123,
   10.1000/xyz". Refusing is right: the field asks for PubMed IDs and the brief does not ask for conversion. But the
   search box on the same page does convert them, and the message does not say so. Add that sentence.

9. [should-fix] `docs/output_quality/results/F4.md`: out of date. It says the tests were not run; OQ-F4-a has since
   passed 356.

10. [nit] `web/templates/result.html:11`: with no organism the line reads " · pathway name" (probed). The page also never
    says which organism the run took from the paper, which matters more now that the organism is optional.
11. [nit] `web/search_routes.py:137`, `search.html`: an organism the search box does not know still says "choose one
    below", although the field may now be left empty.
12. [nit] `web/app.py:296-299`: a PubMed ID box holding only separators (`, ;`) is ignored and the row runs as a
    name-only search (probed).
13. [nit] `web/app.py:397`: `.docx`, `.markdown` and files with no extension get "is not a PDF file"; the message could
    say that .txt and .md are accepted.

## 8811 glue (read only, nothing started)

- [must be settled before the browser run, not a merge blocker] The LLM key and database settings are loaded from the
  `.env` in the project root of the tree that runs (`config.py:57`, `llm/client.py:27,36`), here `C:/t/oq/F4`. Git does
  not bring that file into a worktree, and neither the scripts nor the RESULT mention it. Without it the provider falls
  back to `local` and no job can finish. I did not check whether the file is there: access to that path is denied.
- Jobs will write to the worktree's tracked `data/id_mapping_cache.json` and `data/enrichment_cache.json`. Never commit them.
- Sound: own data directory, database, port and worker lock; bound to 127.0.0.1; stop kills only the two recorded PIDs;
  the lock is cleared only when its holder process is dead; the run function and `PYTHONPATH` point at F4;
  `uvicorn` is installed. The only change in `t2pw_deploy.py` is the ROOT line.
- `start8811.sh` uses `python -c` once for the rate key (copied from the original), which RULES section 3 forbids.
- At review time nothing was listening on 8800 or 8811.

## Checked and found sound

- Name alone: a browser-shaped form with empty file parts gives 303 (probed); `_paper` searches for one paper.
- Pasted text, PubMed IDs, files and a mix: one request, order texts, PMIDs, files; the name is only the scope and no
  search is added. One bad input still refuses the job, and the message names it.
- No organism: the query adds it only when known, the eligibility comparison returns "unknown" with no veto, Stage 0
  reads the organism from the paper, and no scope conflict arises. By reading only. No hard-coded default species found.
- Wrong organism: unlisted is refused with suggestions; listed but wrong gives "no open-access full text" for a name, or
  the scope-conflict text for the visitor's own papers.
- Empty or blank name: refused with a reason. Name required in every mode follows the PO ruling Q-BR-1.
- Upload security: random server names, exclusive create, the client name never used in a path, names reduced to
  `[\w .()-]`, autoescape on; script and traversal names, and script in the name and text fields, came back escaped
  (probed). UTF-16 and binary files are refused. `names.json` is removed when the queue is full.
- Edited tests: three assertions, all listed in the RESULT, all following from brief items 1 and 4. No golden-seam file.
- The mix test and the name-without-organism test both fail on the base code (by reading: PMIDs were dropped in name
  mode; an empty organism gave 400).
- Boundary: only `web/`, `service/inputs.py`, tests and docs. `driver_bridge.py` unchanged. No biology path, secret,
  cache, dependency or new network or LLM call.
- OQ-F4-a: 356 passed, pinned to `C:/t/oq/F4`, 0 surviving processes.

## Not checked

- No real browser, no server, no live run. The `maxlength` cut in finding 1 is standard browser behaviour, not observed.
- Name-only without an organism has never been run end to end. Paper choice and organism reading are unproven.
- SMOKE and the golden suites were not in OQ-F4-a.
- The missing SBML for web jobs (RESULT, brief item 7) is confirmed only as reported; I did not trace it.
