# OQ-14 (Sonnet): an abbreviation keeps the wrong molecule's identifiers

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F5 in `docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-14`, branch `oq/OQ-14-abbreviations`. Scratch `C:/t/vis-runs/scratch/oq/OQ-14/`.

## Defect

The artemisinin paper writes "dihydroartemisinic acid (DHAA)". In the delivered payload, dihydroartemisinic acid
carries the identifiers of dehydroascorbic acid, a different molecule whose abbreviation is also DHAA. In an earlier
pathway, menaquinone "MK" carried the identifiers of the drug MK-571. A wrong identifier is worse than none: the
SBML asserts it as the molecule's identity, and the Rhea anchoring in task OQ-40 will match reactions on it.

## Cause (reported by a scout, not re-read by the planner: confirm it first)

`src/t2pw/mapping/map_ids.py`:

- `_paper_full_name` (about line 7698) finds a "long name (ABBR)" pair in the paper text.
- `_apply_full_name` (about lines 7748-7847) uses it. Reported behaviour:
  - a result from the API source is returned as `not_checked` (about 7788);
  - a short-name or synonym match of low strength is kept unless the full name picks exactly one other record
    (about 7808);
  - if no candidate confirms the full name, the abbreviation's existing mapping is kept unchanged
    (about 7825: `decision: "none"`).
- `confirm_candidate` in `src/t2pw/mapping/compound_confirm.py` (about lines 211-244) accepts a candidate by name,
  synonym, short name, shared id or InChIKey.

So the check only removes a mapping when the full name positively selects another record. When the database does
not know "dihydroartemisinic acid" at all, the wrong short-name hit survives.

Reproduce it: find in the artemisinin run's `final_mapped.json` the compound that carries dehydroascorbic acid's
identifiers, read its mapping provenance, and trace which branch kept it.

## Required behaviour

When the paper states a full name for an abbreviation:

1. A mapped record is kept only if it is confirmed against the **full name** (name, synonym, or structure). A match
   on the abbreviation alone does not confirm it.
2. If the mapped record is not confirmed by the full name, the mapping is dropped. The entity keeps the paper's
   full name, is unmapped, and is reported with the candidate that was refused and why.
3. If the full name confirms a different record, that record is used, as today.
4. An abbreviation with no full name anywhere in the paper behaves as today. Do not widen the task.
5. The same rule holds whichever source produced the candidate. `not_checked` for one source is a hole: close it or
   explain in the RESULT doc why it must stay.

## Check

- `tests/test_oq_14_abbreviations.py`, with stub candidates and no database: DHAA with full name "dihydroartemisinic
  acid" and only a dehydroascorbic-acid candidate ends unmapped; a full name that confirms its record keeps it; an
  abbreviation with no full name is unchanged.
- The existing tests for `_apply_full_name` and `compound_confirm`. Name them in your report. If one asserts that an
  unconfirmed short-name hit is kept, that is the old behaviour: update it and list it.
- This runs before the freeze and needs the database, so a replay cannot show it. The live runs (OQ-80) confirm it.

## Boundary

`src/t2pw/mapping/map_ids.py` (`_paper_full_name`, `_apply_full_name` and their direct helpers only),
`src/t2pw/mapping/compound_confirm.py`, `tests/test_oq_14_*.py`.
Task OQ-10 edits the role default and the transport loop in the same file at the same time: keep your diff local, do
not reformat. OQ-10 merges first; you rebase.
