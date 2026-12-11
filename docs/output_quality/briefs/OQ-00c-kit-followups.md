# OQ-00c (Sonnet, high effort): kit followups

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Then `docs/output_quality/PLAN.md` section 8, and
`docs/output_quality/results/OQ-00a.md` section "Owned by OQ-00c" (on branch `oq/OQ-00a-check-kit`; it is in your tree
once OQ-00a is merged). Worktree `C:/t/oq/OQ-00c`, branch `oq/OQ-00c-kit-followups`, cut from `oq/integration` after
OQ-00a is merged (today OQ-00a is NOT merged: `src/t2pw/vision/checks/output_checks.py` exists only on
`oq/OQ-00a-check-kit`, head `784b6d99`; do not start before the orchestrator says it is in). Scratch
`C:/t/vis-runs/scratch/oq/OQ-00c/`.

## Why

The check kit is the measuring stick for the whole track. Four things are wrong with it today, all checked against the
code on `oq/OQ-00a-check-kit` (code commit `5d3f1801`; later commits are docs) and against the merged OQ-00b
reference (`git -C C:/t/oq/int show c48ff178:docs/output_quality/reference/<slug>.json`):
(A) `score()` crashes on the merged reference; (B) review 4 of OQ-00a left ten findings in `score()` and the
invariants; (C) the kit never switches the Rhea anchoring on, so no kit run has seen an anchored step, and PLAN 8.5
(duplicate by shared anchor) and 8.6 (unbalanced anchored step is an error) are still TODOs; (D) every score is printed
as "scored against an unreviewed reference (OQ-00b)" although OQ-00b is merged.

Nothing here fixes a pipeline defect. You make the measure honest, then re-measure.

## Cause and evidence (every line below was read in the code or run; re-check each before you change it)

**A. The merged reference format is not the format the score reads.** Run `OC.score(payload, reference)` with
`payload = C:/t/vis-runs/out/oq/oq-base16/<slug>/final_payload.json` and the merged reference file:
biotin, irinotecan and urea_cycle raise `TypeError: unhashable type: 'list'` at `output_checks.py:1236`
(`step_enz.get(r.get("target_step"), set())`): `target_step` is now always a list of step ids (biotin 2 of 2 entries,
irinotecan 5 of 5, urea 60 of 60). Artemisinin runs (it has no regulation) but reads `stated.place` as a list in
1 step and reports 6 "key not read by the score" problems. With `target_step` and `place` flattened in a scratch
probe (`C:/t/vis-runs/scratch/oq/oq00c/probe_flat.py`), the score runs but names 9 / 11 / 68 / 6 reference problems
(biotin / irinotecan / urea / artemisinin), all of them format keys the score does not know. Differences from the
format `_REF_KEYS` (line 1034) and the code assume:
- `stated.place` may be a string, null or a LIST (irinotecan 3 steps, urea 2, artemisinin 1); `_c(list)` (line 69) turns it
  into the text "['liver', 'intestine']" (used at 1220 and 1282).
- `regulation[].target_step`: list (above). `regulation[].note`, `quotes_extra`, `tier` exist; `note` and `quotes_extra` are not in `_REF_KEYS["regulation"]`.
- New step keys: `implied` (what the paper only implies, moved out of `stated`: biotin S2 S4 S5, irinotecan I4, urea U5 U6 A5 A11),
  `complete_parts` (artemisinin T2: two Rhea records for one lumped step), `basis` (artemisinin T1), `complete_alt` (known).
- New top-level keys: `proteins` (one entry per enzyme or transporter `{name, role, aka[]}`; 17 / 15 / 44 / 11), `non_proteins`, `non_molecules`, `notes`.
- Removed from the format: `secondary_steps`, `stated_implied`, `lumped_group`. Urea A1 and A2 stay two steps (accepted split, `complete_alt`).
- Format definition: `docs/output_quality/results/OQ-00b.md` section 3 and "Format (new in round 1)" (read it).

**B. Review-4 findings** (`docs/output_quality/evidence/OQ-00a/review-4.md`; line numbers are `5d3f1801`, checked today).
Each: where, failure, and whether the reference format causes it.

| # | where | failure | cause |
|---|---|---|---|
| 1 | 1136-1141 (`stated_mol`), 1210, 1306 | a stated name that matches no `molecules` entry goes to `reference_problems`, but the payload molecule it names still lands in tier-1 `participants.wrong` and in `wrongly_added` | format-independent code gap (the merged urea file now has a `tetrahydrobiopterin` entry, so real data no longer shows it: test it synthetically) |
| 2 | 1293-1302 with 1215-1222 | step place and step enzyme are never compared; a candidate is chosen on chemistry alone. Urea A6 (ARG2, mitochondria of stellate cells) read `equals` via #15, an ARG1 step in hepatocyte cytosol | format-independent |
| 3 | 985 | plural fold needs `len(w) > 5`, so "cells" never folds: 'stellate cells' vs 'cytosol (hepatic stellate cell)', 'Kupffer cells' vs 'Kupffer cell' | format-independent |
| 4 | 997-998 with 1293 | a payload place 'cell' matches nothing, also at a transport end: payload export 'cell' to 'extracellular space' against reference "cell -> extracellular space" reads `missing`; from 'cytoplasm' it reads `equals`. Biotin's payload uses 'cell' | format-independent |
| 5 | 1020-1027 (`_name_variants` splits on ','), 1187 (`aliases`) | a comma fragment such as "mitochondrial" is an identity key: reference "Ornithine carbamoyltransferase, mitochondrial" is 'found' by payload "Carbamoyl-phosphate synthase, mitochondrial" | format-independent (today's references use gene symbols; the urea payload's enzymes carry ", mitochondrial") |
| 6 | 1004-1008 (`_split_places`) | ':' is not split; place fragments that are notes or enzyme names count as missing places | mostly fixed by the merged files (`'as A1'`, `'SN-38 in liver'`, `'circulating CES1'` are gone from `stated.place`); the code gap stays: split on ':' and name any fragment that holds a reference step id or enzyme name in `reference_problems` |
| 7 | tests 780-786 | nit: score-level test had no 'cell' reference place | ALREADY DONE in `5d3f1801` (line 785 sets one). Verify only |
| 8 | 1293 | nit: a transport is a candidate when ANY of its moves joins the stated places, not the move of the stated cargo | format-independent |
| 9 | 815 (`TODO(OQ-40)`) | PLAN 8.5: no two steps share an anchor and a place; only identical in/out/place duplicates are found | needs OQ-40's field (now merged) |
| 10 | 973 (`TODO(OQ-40)`) | PLAN 8.6: an unbalanced ANCHORED step is an error; every unbalanced step is `info` (17 on the four pathways) | needs OQ-40's field (now merged) |

**C. Anchoring.** OQ-40 is merged (`75913c78`). Facts, from `src/t2pw/service/final_payload_reactions.py` and the kit:
- The stage `reaction_anchoring` is registered in `STAGES` (`final_payload_stages.py:128`) but returns `{"skipped": "switch_off"}` unless `T2PW_RHEA_ANCHORING` is 1/true/yes/on (line 64, 1091-1100). `oq_run.py` sets only `T2PW_OFFLINE_CURATOR` (line 17); `oq_inner.sh` exports only `PYTHONPATH` and `T2PW_OFFLINE_CURATOR`.
- The kit calls `apply_output_stages(fm, {"offline": True, "paper_text": ...})`: no fetcher, no cache. The stage then reads `Cache()` = `<tree>/clean_model_cache` (`clean_model/fill/cache.py:10`), which does not exist in `C:/t/oq/int` or the primary checkout. With no fetcher and an empty cache the stage answers no Rhea question and leaves the payload byte-identical (report note "no Rhea lookup was answered"). So setting the variable alone changes nothing. The warm cache from OQ-40 is `C:/t/vis-runs/scratch/oq/OQ-40/clean_model_cache_oq40` (635 files, four study pathways, no fetcher needed). OQ-40's replay with it, per `docs/output_quality/results/OQ-40.md`: 54 reactions, 17 specific anchors, 1 generic, 36 not anchored, 45 added participants.
- What marks an anchored step: `reaction["completion"]` with `source` `rhea` or `rhea_generic` (anchored; `rhea_id`, `balance`, `participants[]` with `coefficient` and `payload_name`) or `none` (not anchored). Coefficients live only there (`final_payload_reactions.py:76-92`). `score()` already reads `completion.source` (line 1260); the invariants do not.
- The kit's `unbalanced_step` check (line ~960-975) counts every stoichiometry as 1, so for an anchored step with a record coefficient of 2 it would report a false imbalance.
- A drawing step's payload row is `_procs(kept, "reactions")[step["idx"]]` (`idx` = `payload_index`, as `says_not_anchored` does at line 1257).

**D. The label.** The text "scored against an unreviewed reference (OQ-00b)" is printed in: `output_checks.py:1114` (`SCORE_PROVISIONAL`) and 1331 (top-level `provisional` of `score.json`); `tests/test_oq_00a_output_checks.py:887-888` (asserts it); `C:/t/vis-runs/oqkit/oq_summary.py:93`; `C:/t/vis-runs/oqkit/README.md:62`; and the evidence copy of the kit (`docs/output_quality/evidence/OQ-00a/oqkit/oq_summary.py:93` and `README.md:62`). The merged reference is `c48ff178`; its four files (sha256 prefixes) are artemisinin `c4bf165c`, biotin `c9e5ed1b`, irinotecan `08e3212b`, urea_cycle `d60e1346`. All OQ-00a kit numbers were scored against the older `a53b33d9` files and are not comparable to what you produce.

## Required behaviour

1. **Read the merged format (A).** `score()` runs on all four merged files with no exception. `target_step` is a list (a target matches the union of the enzymes of its steps); `stated.place` is a string, null or list; keep reading the old shapes (string `target_step`, `secondary_steps`, `lumped_group`) so the OQ-00a tests still hold. Add the new keys to `_REF_KEYS` as documentation or read them, and decide each openly in the RESULT doc: `implied` (a payload molecule or enzyme listed there is neither a recall target nor a wrong addition), `complete_parts` (artemisinin T2: the union of both records is the step's completion), `proteins[].aka` (extra names for enzyme and transporter matching, compared case-insensitively, as OQ-00b section 3 asks). No merged-format key may appear as "key not read by the score" unless it really is unread; a real unread key stays a named reference problem.
2. **Fix findings 1 to 6 and 8 (B)**, each with the test named in the table or the OQ-00a review's probe (`review-4.md` lines 45-70: two probe_b payloads for 2, probe_c for 5, 'Kupffer cells' for 3, the payload 'cell' export for 4, a stated cofactor with no `molecules` entry for 1). Finding 7: verify, no change.
3. **Anchor-aware checks (C), in `invariants()`:**
   - `duplicate_step` by anchor: two reactions with the same `completion.rhea_id` (source `rhea`) and the same place key are an error naming both. Source `rhea_generic` (a class record) is a warning, not an error: one class record may legitimately anchor two different substrates. Keep the existing in/out/place duplicate checks unchanged.
   - `unbalanced_step`: severity `error` for a step whose `completion.source` is `rhea` or `rhea_generic` and whose participants all have formulas, balanced with the record's `completion.participants[].coefficient` (not 1). Unanchored steps stay `info` (counted as 1, as today). Say in the detail whether it is anchored.
   - Remove both TODO comments.
4. **Kit (C):** `oq_run.py` sets `T2PW_RHEA_ANCHORING=1` and passes `ctx["cache"] = Cache(folder=<kit-owned copy of the OQ-40 warm cache>)`, `ctx["today"]` fixed to one constant date, no fetcher, `offline` true. Copy the cache to `C:/t/vis-runs/oqkit/rhea_cache/` (outside any repo, never committed). `OQ_RHEA_ANCHORING=0` turns it off (for an A/B against `oq-base16`). `HEAD.txt`, `stages.json` and `summary.md` print: anchoring on/off, the cache folder and its file count, and the stage's counts (reactions, anchored specific / generic, not anchored, participants added). A pathway with no cache entries must say "no Rhea lookup answered", never look anchored. Update the "6 unbalanced" and "5 duplicates" summary columns so they count the new errors; update `oq_compare.py` if it names those checks.
5. **Re-score against the merged reference (D):** drop the provisional label everywhere listed above: delete `SCORE_PROVISIONAL` and the `provisional` key, change the test at `tests/test_oq_00a_output_checks.py:887-888` to assert the key is absent (list this edit in the RESULT doc with old and new assertion), and remove the sentence from `oq_summary.py`, `README.md` and the evidence copy. The kit reads the reference from `<tree>/docs/output_quality/reference/` (do not set `OQ_REF_TREE`); `HEAD.txt` and `score.json.reference_source` must show the sha256 of the files used.

## Check

- New file `tests/test_oq_00c_output_checks.py`: one test per behaviour above that fails on the OQ-00a code and passes on yours (list-valued `target_step`, list-valued `place`, `implied`, `complete_parts`, findings 1-6 and 8, duplicate by shared anchor and place, generic anchor is a warning, anchored imbalance is an error and a coefficient-2 balanced step is not, unanchored imbalance stays info). Hand-made payloads, no network, no database. `tests/test_oq_00a_output_checks.py` (89 tests) stays green except edits you list.
- Focused run through the queue, model on `C:/t/vis-runs/scratch/oq/OQ-00a-f1.sh` (tree `C:/t/oq/OQ-00c`, tests `tests/test_oq_00a_output_checks.py tests/test_oq_00c_output_checks.py`, then the `tests/test_vision_*.py` chunk, then `ruff check --select E9,F63,F7,F82` on the two files). Zero surviving processes.
- Kit runs through `"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/OQ-00c oq00c-a` (anchoring on) and `oq00c-b` (identical command: `checks.json`, `score.json`, `served.sbml`, `final_payload.json`, `stages.json` sha256-identical), plus `OQ_RHEA_ANCHORING=0 ... oq00c-off` for the A/B. Start with `run_in_background`; never put a timeout on the waiting shell.
- Real-data statements to verify yourself, then put the numbers in the RESULT doc:
  - `stages.json` of `oq00c-a`: 54 reactions, 17 specific, 1 generic, 36 not anchored, 45 added participants over the four pathways (OQ-40 replay r6). If they differ, find out why before going on.
  - the score runs on all four pathways with the merged reference and `provisional` absent;
  - `oq00c-a` against `oq-base16` for the same score fields (`stated_recall_pct`, `stated_wrong`, `completion` counts, `wrongly_added`, `reference_problems`), and which checks changed state; say which change comes from the reference, which from the code fixes, which from anchoring (use `oq00c-off` to separate the last);
  - every `duplicate_step` by-anchor and every anchored `unbalanced_step` the kit reports on the four pathways: read three of each in the payload and say whether the finding is true;
  - re-run the findings 2 and 4 scenarios named in the table on the real payloads (urea A6; biotin S7) and say what they read now.
- Anchoring on may change what other checks see (added participants in the drawing and the SBML, `model_vs_drawing`, names, place checks). Report every check whose count moves between `oq00c-off` and `oq00c-a` with one line of cause each; do not hide or filter any. OQ-60 and OQ-70 (labels for database-added molecules) are not merged: say if a finding is only that.

## Boundary

`src/t2pw/vision/checks/output_checks.py` (every finding above is in it; the orchestrator's short form of this boundary left it out), `tests/test_oq_00a_output_checks.py` (only the edits named above), `tests/test_oq_00c_*.py`, `C:/t/vis-runs/oqkit/` and the copy of the kit at `docs/output_quality/evidence/OQ-00c/oqkit/` (make it identical, check with `diff -rq`; do not copy `rhea_cache/`). No other source file. If a check needs a hook in the renderer, the exporter or the anchoring stage, record it as an open question. The reference files are OQ-00b's and are not edited: a defect in them goes to the RESULT doc, with the step id.

## Not yours

Fixing any defect the kit finds in the pipeline. Switching the anchoring on in the server environment. Labels for database-added molecules in the drawing and the SBML (OQ-60, OQ-70). Wrong identifiers ('APC', 'dihydroartemisinic acid'): still no check; needs an offline ChEBI name source, leave it listed as open.

## Addition at OQ-00a merge (orchestrator, from OQ-00a review 5)

- A molecule that comes from another member of a lumped group is never counted as wrongly added, even when it is
  ATP or water. Decide per the reference whether it should count, fix the check, and test both sides.
- OQ-00a RESULT corrections: the OQ-00c list item 7 is marked "not fixed" but was fixed; line ~210 says "4 of 4
  right", it is 3 of 4. Correct them in a docs commit on this branch.
