VERDICT: APPROVE
Reviewed: oq/F4-input-types b29d488c..a09258f9 (code 01f0b397, integration 45356f7a merged), round 3

Every finding of review 2 is fixed. "Probed" means run with the web test client through bounded_run: `probe_r3.py` in
`C:/t/vis-runs/scratch/oq/review-F4-3/`, plus the round 2 `probe.py` again on this head. No server, no network, no LLM,
0 surviving processes.

## Findings (most severe first)

1. [should-fix] `web/app.py:341-344` (`again`): the "files were not kept" line is shown once and then forgotten. Probed: PDF +
   organism typo gives 400 with the line; a second submit with another typo and the empty file box gives 400 WITHOUT the
   line; the third submit, typo fixed, gives 303 and a name-only job. The visitor was told one page earlier, so this is not
   the silent loss of review 2, but the page they act on last says nothing. Fix: a hidden field with the lost names that
   `again` repeats until files arrive, or a confirm box "run without the files".
2. [should-fix, before anyone relies on 8811] the `.env` redirect has never run. By reading it is right (below). The cheap
   first check is one job on 8811 that gets past its first LLM call.
3. [nit] `templates/submit.html:22`, `templates/help.html:18-19`: both still read as a limit per file ("a text file may be up
   to 1,000,000 characters"). The cap is now for all text files of a submission. The refusal message itself is clear.
4. [nit] `results/F4.md`: "39 cases" is now 43. The review 1 section still says to copy `.env` by hand, which the newer
   section replaces. The title still names 4986ff2a as the code.

## Review 2 items, each probed

- Files not kept: the line and the sanitised names appear for a bad organism, bad email, missing name, bad PubMed ID, a file
  in row 3 with the error in row 1, 11 files, a fake PDF, a damaged PDF (after the rate slot), 429 and 503 queue full.
  It is absent on the first visit and when no file was sent. Choosing the file again gives a job with 1 file.
- File names in that line: script, img, svg, `</li></ul>`, `{{7*7}}`, CR/LF and right-to-left names, sent by the normal
  client and as a hand-made multipart body with real quotes. No live markup; the line holds none of `< > " ' & { }`.
- Cap per submission: 2 x 600,000 in one row, in two rows and in Greek, 10 x 1,000,000, and 500,000 + 500,001 are all refused,
  and none cost the single rate slot. The next submit (two text files, 999,999 characters after CRLF, plus a PDF) is
  accepted. `save_uploads` refuses on its own too and leaves no file on disk.
- NUL at byte 0, 8191, 8192, 9000 and 900,000: refused, rate slot kept.
- The long-paste text of the 400 page appears on a POST only. The cap comment in `limits.py` is corrected.
- Five input types, sent as a browser sends them, up to `driver_bridge._paper` (PubMed and name search stubbed): name only,
  paste, PubMed IDs, upload (.txt and .md) and the mix each arrive complete and in order.
- All round 2 probes (paste, Unicode, CRLF, PubMed lists, long names, 8 MiB fields, outage text, escaping) still hold.

## Focused run and merge

- OQ-F4-c: 370 passed, exit 0, 0 surviving processes, pinned to `C:/t/oq/F4`. The committed log is identical to the original.
  Source and tests are unchanged between the merge commit it ran on and the head.
- The merge changed nothing in `web/`, `service/inputs.py` or the new test file. No cache, secret, golden-seam file or new
  dependency in the diff. Edited tests are the three assertions already accepted in reviews 1 and 2.

## The 8811 launch path (glue in `C:/t/vis-runs/scratch/oq/F4/glue/`, not committed; judged by reading)

- Does the app honour `T2PW_ENV_FILE`? The app itself does not know the variable. The scratch `sitecustomize.py` does it:
  Python loads it at start-up from PYTHONPATH and it replaces `dotenv.load_dotenv`. The two places in `src/` that load the
  project `.env` (`config.py:49-58`, `llm/client.py:17,36`) import the name from `dotenv` afterwards and pass
  `<tree>/.env`, so both are redirected, with `override` kept. Every process in the chain (bounded_run, uvicorn, worker, its
  child, the inner run, the view generator) inherits the environment and PYTHONPATH and none of those runs with `-I`. The
  one `-I` child (`limits.py:321`, PDF page count) needs no settings.
- If the redirect failed, the job would have no provider settings and fail or fall back; it would not expose the key.
- Would it print or log the key? No path found. The glue prints nothing, bounded_run records the command line and not the
  environment, and the raw-reply file (`T2PW_KEEP_RAW_LLM=1`) holds replies and redacted errors, no headers or keys.
- Port 8800: not touched. Fixed port 8811 on 127.0.0.1, own database, work folder, logs and structure cache. It shares only
  the PathBank index (opened read-only) and the file mirror. Its jobs take the same machine-wide heavy lock, so they wait
  for a job of 8800 and the reverse.
- Stoppable by PID: yes. Both bounded_run processes are children of the script's shell, which waits for them; their PIDs go
  to `data8811/pids` and `stop8811.sh` kills only those two trees. Checked with the same start-and-record lines and a 12 s
  sleeper: 5 of 5 recorded PIDs were the right ones and all stopped. If the shell is killed first, the PID file remains
  and `stop8811.sh` still works. After a reboot, delete `data8811/pids` first, since those numbers may belong to others.
- Watch: a live job from this tree writes to the tracked `data/*_cache.json` of the F4 worktree. Do not commit them.

## Not checked

- No real browser, server or live job. The `.env` file was not opened. (One of my listing commands named `.env` and was
  blocked by the deny rule; nothing was read.)
- Whether `.env` holds `T2PW_*` settings that replace those of `start8811.sh` once the LLM client loads (it loads with
  `override=True`; only the provider and model names are protected).
- SMOKE and the golden suites on this head. Real PubMed fetch, name search and PDF text extraction.
