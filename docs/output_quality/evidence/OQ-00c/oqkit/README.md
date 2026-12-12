# Output Quality check kit (OQ-00a, OQ-00c)

What every Output Quality task is judged by. It replays saved pipeline runs through the code of one tree and measures the result
against PLAN section 8. No LLM, no network, no pipeline run: it reads `final_mapped.json` of a saved run and does what the server does.

## Run it

    # one queued heavy job (MINGB 4); start with run_in_background and wait for the completion notice
    "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/oqkit/oq.sh <tree> <label> [<runs-file>]
    "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/oqkit/oq_compare.sh <labelA> <labelB>

- `<tree>`: a worktree path, for example `C:/t/oq/OQ-02`. Its `src` is put on `PYTHONPATH`; `T2PW_OFFLINE_CURATOR=1`.
- `<label>`: names the output folder `C:/t/vis-runs/out/oq/<label>/`. The base run on unchanged code is `oq-base`.
- `<runs-file>`: lines `slug<TAB>run_dir`, a `run_dir` holds `final_mapped.json`. Default `C:/t/vis-runs/oqkit/runs-study.tsv`
  (biotin, irinotecan, urea_cycle, artemisinin: the four study runs of RULES section 4).
- `OQ_REF_TREE=<folder>` (environment, optional): read the references from `<folder>/docs/output_quality/reference/<slug>.json` instead of `<tree>` (for a tree that has none yet). Score cell: `reference problems N` counts stated names that match no entry of the reference's `molecules` (named in `score.json` `reference_problems`; they are never scored as molecules).
- `DRYRUN=1 oq.sh ...` prints the queued command and stops. `oq_one.sh <tree> <label> <runs-file>` runs `oq_run.py` through `bounded_run.py`
  for ONE pathway at a time while developing a check. It does not take the heavy lock and does not check free memory (no PNGs, no summary, no HEAD.txt either),
  so never run it beside another heavy job.
- Rhea anchoring (OQ-00c): `oq_run.py` sets `T2PW_RHEA_ANCHORING=1` (the stage is OFF in code, OQ-40; the server environment is untouched) and gives the stage
  `ctx["cache"]` = the kit's own copy of the OQ-40 warm cache `C:/t/vis-runs/oqkit/rhea_cache/` (635 files, NOT in the evidence copy, never committed), a fixed `ctx["today"]`
  (2026-12-01), no fetcher, `offline` true: the stage answers from the cache only and writes nothing to it. A pathway with no cache entry says "no Rhea lookup answered" and
  its payload is unchanged. `OQ_RHEA_ANCHORING=0` (environment) turns it off, for the A/B. `HEAD.txt`, `<slug>/stages.json` (`anchoring`) and `summary.md` print on/off, the
  cache folder and file count (before and after: they must be equal) and the stage counts (reactions, anchored specific / generic, not anchored, participants added).
- The reference hashes in `HEAD.txt` and `score.json` `reference_source.sha256` are of the file with LF line ends, which is the committed file; a Windows checkout has CRLF and a raw `sha256sum` differs.
- Logs: `C:/t/vis-runs/logs/oq/oqkit-<label>.{log,json}`. Do not put a timeout on the shell that waits for `oq.sh`: killing it strands the lock.

## What it does per pathway

1. loads `final_mapped.json` of the run;
2. applies `t2pw.service.final_payload_stages.apply_output_stages(payload, ctx)` when the tree has it (task OQ-02; the kit works before it lands;
   `stages.json` says whether it ran and what it reported);
3. builds what the server serves: `build_big_payload`, `view(DEFAULT)`, the strict quarantine (`generate._kept`), the drawing model, the drawing in the
   `auto` choice (via `generate.generate`) and in `bands`, `cell`, `spine`, and the SBML (`generate.generate(..., "sbml")`, layout included);
4. runs `t2pw.vision.checks.output_checks.run_all`, and `score` when `<tree>/docs/output_quality/reference/<slug>.json` exists (otherwise the score is
   skipped and says so).

## Output, `C:/t/vis-runs/out/oq/<label>/`

| file | what |
|---|---|
| `summary.md` | one table, a row per pathway, one number per PLAN section 8 item; findings per check below it |
| `HEAD.txt` | tree, commit SHA, `git status --porcelain` at the start, the sha256 of each reference file, and the anchoring state and counts per pathway |
| `<slug>/final_payload.json` | the payload after the stages |
| `<slug>/{auto,bands,cell,spine}.svg` | the drawings |
| `<slug>/served.sbml` | the SBML the server serves |
| `<slug>/checks.json` | every finding `{check, severity, where, detail}`, counts per check, input sizes. Sorted, no time, no machine: byte-identical for one tree |
| `<slug>/score.json` | the reference score (tier 1, tier 2, must_not_appear) or the reason it was skipped |
| `<slug>/drawing.json` | per style: crossings, backward product arrows, node overlaps, truncated labels, size (PLAN item 9) |
| `<slug>/png/<slug>_<style>.png` | hi-res pictures (Playwright from `C:/t/e2e3-venv`) |
| `run.json`, `shoot_jobs.json` | which pathways ran; the picture list |

A pathway that raises writes `<slug>/error.txt` and the others still run.

## The checks (`src/t2pw/vision/checks/output_checks.py`, pure functions)

Severity: `error` is a defect, `warning` needs a look, `info` is context (balance).

- `model_vs_drawing` (item 2): every row of the output model is in the payload the drawing is built from, in the drawing model, and drawn in every
  style; every drawn node is in the model; what the drawing model withholds or does not draw is named. The renderer has no named hidden list yet,
  so an entity no step uses is reported as a warning.
- `drawing_vs_sbml` (item 3): same steps, same participants with the same role in the same place, one SBML species per drawn molecule in a place,
  the same regulation links. A transporter's own place is not compared (it is the membrane pill, which depends on the style).
- `names` (item 4): a displayed name that is not the paper's `raw_name` and not a name or synonym of its mapped record; SBML species no row declares.
- `invariants` (items 5, 6, 7, 8): `shared_identifier`, `repeated_row`, `duplicate_step`, `duplicate_step_main` (cofactors ignored, warning),
  `near_duplicate_names`, `transport_same_place`, `transport_without_transporter` (warning), `place_gap`, `place_label`, `sbml_valid` (libsbml; when libsbml is missing it is `info` "NOT validated" and summary column 8 says "not validated", never 0), `sbml_structure` (second reader, ElementTree, no libsbml: dangling species and compartment references, duplicate ids),
  `sbml_layout`, `stoichiometry_not_stated`, `unbalanced_step` (ChEBI formulas. A step anchored to a Rhea record (`completion.source` `rhea` or `rhea_generic`) whose participants all have formulas is balanced with the record's `completion.participants[].coefficient`: an imbalance is an `error` and the detail names the record. Any other step is `info`, stoichiometry counted as 1, the detail says "not anchored").
  `duplicate_step` also fires for two steps anchored to the same Rhea record in the same place: `error` for a specific record, `warning` for a class record (`rhea_generic`, which may stand for two different substrates). Summary column 5 counts the errors, 6 shows anchored errors / not anchored info.
- `score(payload, reference)` (item 1; reads the merged OQ-00b reference format: list-valued `target_step`, `stated.place` as text, null or list, `implied`, `complete_parts`, `proteins[].aka`; the old `string target_step`, `secondary_steps` and `lumped_group` still read. A molecule stated or recorded by another step the same payload step answers, or by any member of a `lumped_group`, is no addition for it. `complete_alt`, `stoichiometry` and `stated_implied` are named in `reference_not_scored`; any other key it does not know is named under `reference_problems`): tier 1 paper-stated recall and wrong items for participants, enzymes, transporters, places, regulation;
  tier 2 completion per reference step (equals, not_anchored, partial, incomplete, wrong, missing, and reference_problem for a step whose stated names resolve to nothing: named, not scored, not counted; `secondary_steps` are scored with their tier; a payload step is a candidate only in the stated direction and, for a transport, between the stated places; places are matched one reference place at a time and a payload place 'cell' matches nothing) and wrongly added participants; `must_not_appear`.
  Molecules match on ChEBI first, then folded name or `aka`.

Items 9 and 10 need two runs: `oq_compare.sh` shows the drawing numbers moved and whether `checks.json` is byte-identical.
Item 11 (independent review) is a person.

## Reading a comparison

`oq_compare.sh <A> <B>` writes `C:/t/vis-runs/out/oq-compare/<A>__<B>/compare.md` (per pathway: byte-identical or not, errors and warnings A -> B,
findings only in A (fixed) and only in B (new), counts per check that moved, score and drawing numbers that moved, the anchoring block of `stages.json`) and
`pairs/<slug>_<style>.png` (A left, B right).

## Tests

`tests/test_oq_00c_output_checks.py`: one test per OQ-00c behaviour (merged reference format, review-4 fixes, anchor-aware invariants).
`tests/test_oq_00a_output_checks.py`: a passing case for most checks and a failing case for each finding kind named in RESULT section "Review 1" (tiny payloads through
the real drawing model, drawing and SBML export); see the RESULT doc for the finding kinds that have no test of their own.

A pathway's outputs are cleared at its start, and `error.txt` outranks everything else: `oq_summary.py` shows a FAILED row with no numbers and `oq_compare.py`
shows NOT COMPARED, never "byte-identical", for a pathway with an `error.txt` on either side.
