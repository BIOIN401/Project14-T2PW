# FU-2: a failed PathBank marker write keeps the result image (Q-FU1-1)

Branch `ws/FU2-marker-keeps-image`, code commit `dc106fa4` (from `webserver/refactor` `d8bfcee7`).

## Change
`src/t2pw/service/pathway.py` (end of `run_pathway`, that block only): `image_path` is set right after the PNG
write succeeds. The marker unlink/touch moved into its own `try/except OSError` (in an `else`); on failure it logs a
warning and adds nothing to `result.warnings`, so the page shows the image without the PathBank credit marker.
A failed PNG write still gives the "could not be written" warning and no image.

## Test change (intended)
`tests/test_fu1_pathbank_marker_lifecycle.py::test_touch_oserror_drops_image_today` documented the old behaviour and
pointed to Q-FU1-1. It is replaced by `test_touch_oserror_keeps_image_without_marker`, asserting: PNG on disk,
`image_path` set, no marker, no "could not be written" warning. Changing those assertions is the point of the task.

## Results
- Focused (lifecycle, run_pathway, result_render, `test_web_*`): 415 passed, BW_EXIT=0, 0 survivors (`evidence/FU-2/focused.log`).
- suite2 at `dc106fa4`: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 370 (1 skipped), web 85, all exit 0,
  BW_EXIT=0, 0 survivors (`evidence/FU-2/suite2.log`).

## Open questions
None. Note: if `unlink` of an old marker fails but the new render is PathBank, a stale marker from a draft-image run could
survive; the same applies in the reverse direction. Only reachable on a failing filesystem; not handled (smallest change).

## Review verdict and merge (orchestrator, 2026-11-28)

- Independent ws-reviewer on `7579fcb5`: **APPROVE WITH NOTES**. Every path checked: success unchanged; a failed PNG
  write still warns with no image; a failed marker touch keeps the image, no marker, log only; flag off unchanged.
  Notes: a failed unlink of a stale marker could leave the PathBank credit on a draft image (very unlikely; noted
  above); an inline `import logging`; focused log has no HEAD stamp.
- Merged as `3b431273` (`--no-ff`) = webserver/refactor `d8bfcee7` + `ws/FU2-marker-keeps-image` `7579fcb5`, in
  `C:/t/merge-fu2`. Gates (`evidence/FU-2/logs/merge-fu2-gates.log`, tree clean): SMOKE **511**; golden **2 / 8 / 4 /
  24**, unedited; equivalence **8 / 14 / 6**; vision **370 + 1 skipped**; web **85**; pwml **360**; render **49**;
  service + web + marker tests **415**. `BW_EXIT=0`, **FINAL SURVIVING COUNT 0**. Pushed `3b431273`.
