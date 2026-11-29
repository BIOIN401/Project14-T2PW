# FU-1: small follow-ups

Branch `ws/FU1-small-followups` from `webserver/refactor` 9f9b2c69. Boundary kept: `scripts/webserver/`, `src/t2pw/web/`, one new test file, this doc, `evidence/FU-1/`.

## 1. PWML export query cache
`scripts/webserver/pathbank_to_pwml.rb`: the `ids.each` loop now runs inside `ActiveRecord::Base.cache do ... end` (3 added lines; body not re-indented to keep the diff minimal). `tx_read_only`, the `SET SESSION ... READ ONLY` and the `aws.yml` stub are untouched.

Proof, PW002048 through the queue (`evidence/FU-1/export-PW002048.log`, `.json`): `PWRES ok, bytes 474899, secs 67.2`; wrapper duration 84.1 s; 0 survivors; BW_EXIT=0.
- Size is exactly the 474,899 B of the W10b runs. I had no earlier PWML file of this pathway on disk to hash, so "byte-identical" rests on equal size plus the exporter doing the same queries (the cache only answers repeats); SHA-256 of this output: `05dd5cde066f7c6559b6955f1d1849975510b2e7da24588f5ab45bbe1ada7b52`, so a later run can compare.
- Time 67.2 s matches the W10b profile with the cache (68.7 s) and is far from the 281.5 s uncached.
- First attempt failed in 0.2 s (`ModuleNotFoundError: t2pw`): I passed `python -I`, which ignores `PYTHONPATH`. Not a code problem; re-run without `-I`.

## 2. VIS-6 review notes
- F2 done: `web/views.py` imports `PATHBANK_MARKER` from `t2pw.service.pathway` and uses it. (My first edit missed because the file is CRLF; the focused run caught it as 4 NameError failures, fixed in the next commit.)
- F3 done: `tests/test_fu1_pathbank_marker_lifecycle.py` (4 tests, pipeline mocked): marker written on PathBank render; absent with the draft image; a stale marker is removed when a draft image replaces it; and a test documenting the OSError case below.
- F1 (the "byte-identical" wording in `VIS-6.md`): orchestrator-only file, not touched. Please correct it.
- F4: skipped as instructed.

## 3. Skipped / notes
- Item 3 (W10 R-leftovers): none left.
- VIS-8 N1: in `VIS-8.md` the coenzyme A verdict cell says "better" while its text says mixed. Orchestrator-only file, not touched. Please fix.

## Open question
**Q-FU1-1. A failed `touch()` of the marker drops the image.** In `service/pathway.py` `run_pathway`, the PNG is written, then the marker is unlinked/touched, all in one `try ... except OSError`. If `touch()` raises after the PNG is on disk, the handler adds the warning "the pathway diagram could not be written" and `result.image_path` stays unset, so the page shows no image though the file exists (pinned by `test_touch_oserror_drops_image_today`).
Options: (a) leave it (a failure of `touch` right after a successful write of the neighbouring file is very unlikely; cost nothing); (b) set `image_path` right after the PNG write and wrap only the marker in its own `suppress(OSError)`, so the image survives and only the credit line is lost (about 3 lines in `service/`; the test's last assertion flips); (c) as (b) but also warn "credit marker not written". Recommendation (b). Needs a `service/` change, which this task did not make.

## Gates
Focused (new test + test_service_result_render + tests/test_web_*.py): 308 passed, 0 survivors, BW_EXIT=0 (`evidence/FU-1/focused-tests.log`). The first run had 4 failures, the CRLF import miss above.

suite2 on clean tree, HEAD 5e70d4b6: SMOKE 511 passed, golden 2/8/4/24, equivalence 8/14/6, vision 370 passed 1 skipped, web 85 passed; 0 survivors, BW_EXIT=0 (`evidence/FU-1/suite2.log`).

## Review verdict and merge (orchestrator, 2026-11-28)

- Independent ws-reviewer on `1045bcad`: **APPROVE WITH NOTES**. The Ruby change only wraps the export loop in
  `ActiveRecord::Base.cache`; READ ONLY and the aws.yml stub are unchanged. `PATHBANK_MARKER` is the same string as
  the old literal. The 4 tests drive the real `run_pathway` marker code. Notes: "byte-identical" for the cached export
  rests on equal size plus a recorded SHA-256 (no earlier hash existed); the committed blobs of `views.py` and the
  `.rb` file have LF endings, so the "CRLF file" remark above is a working-tree (autocrlf) effect.
- Q-FU1-1 (a failed marker `touch()` drops the image): orchestrator decision under PO delegation, option (b), set
  `image_path` right after the PNG write and guard only the marker; a small `service/` reliability fix, dispatched as
  a separate task.
- Merged as `4d209d54` = webserver/refactor `595acbd4` + `ws/FU1-small-followups` `1045bcad`, no conflicts, in
  `C:/t/merge-fu1`. Gates (`evidence/FU-1/logs/merge-fu1-gates.log`, tree clean): SMOKE **511**; golden **2 / 8 / 4 /
  24**, unedited; equivalence **8 / 14 / 6**; vision **370 + 1 skipped**; web **85**; pwml **360**; render **49**;
  service + web + the new marker tests **415**. `BW_EXIT=0`, **FINAL SURVIVING COUNT 0**. Pushed `4d209d54`.
