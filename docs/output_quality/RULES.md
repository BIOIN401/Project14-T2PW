# Output Quality track (OQ): rules for every agent

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read this file fully before your brief. Your brief names your task, worktree, branch and file boundary.

## 1. What we are building

Give T2PW a paper and it gives back two things, and only these two things count:

1. A pathway diagram from our own renderer (`src/t2pw/vision/diagram/render.py`): complete and correct. Every
   substrate, product, cofactor, by-product, enzyme, transporter, location and direction.
2. An SBML file that matches that diagram exactly and is just as complete.

PWML is not a deliverable. The PWML exporter must keep running without errors, but its content follows the payload.

## 2. Product-owner decisions for this track (given in chat, 2026-12-08)

These override older documents where they conflict (PRODUCT_CONTRACT section 1, "do not edit the data much",
web-server merge gate 6 "no biology changes").

- **D-OQ1.** Participants the paper does not state (cofactors, by-products, stoichiometry) MAY be added when they come
  from a curated database record. Each added item carries its source and accession (for example `RHEA:12345`) and is
  drawn so a reader can tell it from what the paper states. An LLM never writes an equation: it may only choose
  among database candidates, and "none" is always an allowed answer.
- **D-OQ2.** This work runs on its own track: integration branch `oq/integration`, task branches `oq/<ID>-<slug>`.
  Code under `src/t2pw/pipeline/`, `pwml/`, `mapping/`, `rag/`, `curation/` and `llm/prompts/` may be changed when a
  brief says so. The guard hook only blocks those paths on `ws/*` branches.
- **D-OQ3.** Regulation links (activation, inhibition) are drawn by default when a pathway has 12 or fewer of them.
  Above 12 they stay hidden behind the existing count and toggle.
- **D-OQ4.** Any code, prompt, rule or design may be changed or thrown out if that is what correct output needs.

Still binding, without exception:

- Never invent. Anything not stated by the paper and not taken from a database record is left out and reported as
  "not stated". A labelled gap is correct output; a guess is a defect.
- Provenance labels on everything added or changed: `paper`, `db` (with accession), `inferred`, `default`.
- The drawing and the SBML must agree. If you change one, check the other.
- No output may get worse. If you cannot show that, stop and write it up.

## 3. Hard mechanics (each of these has broken a previous night)

- **Never run `python -`, `python -c`, or any heredoc into python** (`python - <<EOF`, `cat <<EOF | python`). Write a
  script file with the Write tool under your scratch dir and run that file. This has hung five agents.
- Python is `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe -I` with
  `PYTHONPATH=<your worktree>/src` and `T2PW_OFFLINE_CURATOR=1`. Worktrees have no venv. **Exception: the python
  that runs `pinned_pytest.py` takes no `-I`** (it drops `PYTHONPATH`, and pinned_pytest then exits 98), as in
  `C:/t/vis-runs/suite2.sh`.
- Git bash by full path: `"C:/Program Files/Git/bin/bash.exe"`. A bare `bash` inside a wrapper is WSL.
- **Every pytest, replay, render batch and pipeline run goes through the queue**, one heavy job machine-wide:
  `"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh HOLDER LABEL TIMEOUT JSON MINGB LOG -- cmd`
  Waiting for the lock is normal. MINGB 2 for focused tests, 4 for suites and live runs.
- Every pytest has `--basetemp=<dir>` (create the parent first) and runs through
  `docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree <tree>` with no `--` separator. Never `-n auto`.
- A single quick render or check of ONE pathway may use
  `docs/pwml_recovery_sprint/evidence/bounded_run.py --label <l> --timeout 300 --json <log>.json -- <python> -I <script>`
  without the heavy lock. One at a time.
- Never combine `&` with run_in_background. Kill only PIDs you started. `taskkill /IM`, `pkill python` are forbidden.
- Never read or print `.env`. Never write a key, DB host or port anywhere. Database access is SELECT only, through
  the repo's own connection helpers.
- Never commit: caches (`data/enrichment_cache.json`, `data/id_mapping_cache.json`), `*quarantine_report.json`,
  `.env`, `.claude/settings.local.json`, anything under `runs*/`, `out/`, `outputs/`, `tmp/`.
- The primary checkout `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW` is READ ONLY for workers. Work only in
  your worktree on your branch. Never merge, never push to `oq/integration`, `webserver/refactor` or `main`.
- Command hygiene: one simple command per Bash call. No `rm -rf`, no `sed -i`; edit files with Write/Edit.
  If a command hangs on a prompt or is denied, stop and report. Never route around the guard hook.
- Never touch `C:/Users/Angad/Desktop/SummerBIOIN/smpdb`.
- Golden-seam test files are never edited: `test_batch_driver_seam_golden.py`,
  `test_c011_freeze_seam_golden_equivalence.py`, `test_streamlit_stage8_export_contract.py`,
  `test_streamlit_quarantine_boundary.py`. Another existing test may be changed only where your brief's required
  behaviour contradicts its old assertion. List each such edit in your RESULT doc with the old and new assertion.
- LLM calls cost the product owner money. No live pipeline run and no LLM call unless your brief says so.

## 4. Inputs every task can use

The four study pathways, each a finished run directory (paper text, every stage file):

| slug | run directory (under `C:/t/vis-runs/new1203-out/legs/`) |
|---|---|
| biotin | `biotin/2026-12-04_1652/papers/PMC12642757/strict` |
| irinotecan | `irinotecan/2026-12-04_1856/papers/PMC13246723/strict` |
| urea_cycle | `urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict` |
| artemisinin | `artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict` |

- Paper text: `../01_source_text.txt` beside each `strict` folder.
- Stage files in each: `stage1_payload.json`, `merged_payload.json`, `final_mapped.json`, `quarantine_report.json`,
  `removed_entity_report.json`, `LEG_TRACE.jsonl`. Some are 1 MB: grep them, do not read them whole.
- Today's delivered drawings and SBML: `C:/t/vis-runs/out/final-1205b/` (`png/`, `<slug>.sbml`, `ASSESSMENT.md`).
- The nine older showcase pathways (regression set): `C:/t/vis-pw12-work/show/d1203/<slug>/` and
  `C:/t/vis-pw12-work/item6/d1203/ent-item6/`, drawn by `C:/t/vis-runs/kit/redraw.sh`.
- The plan with every finding and its evidence: `docs/output_quality/PLAN.md`.
- The check kit, once task OQ-00a lands: `C:/t/vis-runs/oqkit/` (README there).

## 5. How to work

1. **Confirm the cause before you change anything.** Your brief states a cause and says whether it was verified or
   only reported by a scout. Reproduce it on the named pathway. If the cause is different, stop and report: a fix in
   the wrong place is a second bug.
2. Fix it where every caller routes through, once. Grep the callers of what you touch.
3. Reuse what exists. Look for a helper before you write one. Keep the diff small; do not reformat or move code.
4. Leave one runnable test per behaviour you changed, in a new file `tests/test_oq_<ID>_*.py`.
5. Check both deliverables on the four study pathways before you report, with the check kit when it exists.
6. Commit code and tests in one commit, docs in another, with explicit pathspecs. Write the message to
   `C:/t/vis-runs/msgs/oq-<ID>-<n>.txt` and use `git commit -F`. End the message with
   the `Co-Authored-By:` line your own session instructions give (if they give none:
   `Co-Authored-By: Claude <noreply@anthropic.com>`). `git status --porcelain` must be clean of your files afterwards.

## 6. What you hand back

A RESULT doc at `docs/output_quality/results/<ID>.md` in your worktree, and evidence files under
`docs/output_quality/evidence/<ID>/` (never a file named `*quarantine_report.json`). The RESULT doc holds:

- what was wrong, with the evidence you reproduced;
- what you changed and why there;
- before and after on the four study pathways (counts, not adjectives);
- what you tried that did not work;
- open questions, each with options and their cost;
- every existing test you edited, with old and new assertion.

Then a final message under 40 lines: head SHA, files changed, root cause in three lines, the focused test files to
run, before/after numbers, open questions, any rule slip. State plainly what you did not verify.
