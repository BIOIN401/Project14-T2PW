# OQ-11 (Sonnet): biotin is renamed "glycogen"

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F4 in `docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-11`, branch `oq/OQ-11-name-index`. Scratch `C:/t/vis-runs/scratch/oq/OQ-11/`.

## Defect

The paper is about biotin. In the delivered drawing and SBML the end product of the pathway is called "glycogen".
It carries biotin's correct identifiers (HMDB0000030, KEGG C00120, CHEBI:15956).

## Cause (verified by the planner; confirm it yourself first)

1. **A corrupt record.** In `data/pathwhiz_id_db.json`, `compounds.by_id["20"]` is
   `{"name": "glycogen", "hmdb": "", "kegg": "", "chebi": "", ...}`, while `compounds.hmdb["HMDB0000030"]`,
   `compounds.kegg["C00120"]` and `compounds.chebi["15956"]` all point at id 20. It is the only inconsistent record
   of 55 (115 index entries checked).
2. **An unchecked rename.** `src/t2pw/pwml/compound_resolution.py`, about lines 296-320: when the live database left
   no canonical name, the resolver looks the row's ids up in that index and sets `row["name"] = canonical`,
   `row["db_status"] = "matched_offline_name_index"`. The paper's name is kept only in `raw_name`. Nothing checks
   that the record it found really is the same molecule. The lookup is `name_index.compound_canonical` in
   `src/t2pw/pwml/name_index.py` (about lines 90-107).

A scout reported that the builder (`src/t2pw/mapping/build_pathwhiz_id_db.py`, about lines 173-183) writes the index
entries and the `by_id` record from the same XML element, so the committed file should not be able to disagree with
itself. Find out how it came to: two source files reusing id 20, a first-wins index against a last-wins `by_id`, or
a hand edit. The answer decides whether other records can go wrong the same way.

## Required behaviour

1. **The index cannot rename on a record that contradicts itself.** A lookup that reaches a `by_id` record through
   an identifier must find that same identifier on the record. If the record does not carry it, the lookup returns
   nothing and the miss is reported (which id, which record, which name was refused). This is the guard; it must
   hold even if the data file is wrong again tomorrow.
2. **The data is right.** Record 20 describes one molecule consistently. If the builder is the cause, fix the builder
   so a reused id is reported as a conflict instead of being half-overwritten, and regenerate or repair the file.
   If you cannot tell which molecule id 20 should be, remove the contradiction in the safe direction: no rename.
3. **A consistency test for the whole file**: every index entry points at a record that carries that identifier.
   It runs on the committed file, so a future bad record fails the suite.
4. Renames that are correct today keep working. The resolver's docstring names one: "H+ -> Hydrogen Ion". Show a
   before and after of every rename the four study runs would get (the `name_canonicalization` report lists them).

## Check

- `tests/test_oq_11_name_index.py`: the guard refuses a contradictory record; a consistent record still renames; the
  file-wide consistency test.
- A script that applies the resolver's rename step to the compounds of the four study runs' `final_mapped.json`,
  before and after: the only change is that biotin keeps its name. Save both lists as evidence.
- The existing tests for `compound_resolution`, `name_index` and `prefreeze_resolution`. Name them in your report.

## Boundary

`src/t2pw/pwml/compound_resolution.py`, `src/t2pw/pwml/name_index.py`,
`src/t2pw/mapping/build_pathwhiz_id_db.py`, `data/pathwhiz_id_db.json`, `tests/test_oq_11_*.py`.
`data/pathwhiz_id_db.json` is a small reference file, not a cache: it may be committed. The two cache files under
`data/` may not.

## Not yours

Which name the drawing displays (the paper's own name or the database name) is task OQ-50.
