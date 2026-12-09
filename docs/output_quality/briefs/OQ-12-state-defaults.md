# OQ-12 (Sonnet): blood, bile and "extracellular" become "cell"

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F9 in `docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-12`, branch `oq/OQ-12-state-defaults`. Scratch `C:/t/vis-runs/scratch/oq/OQ-12/`.

## Defect

- Irinotecan: Stage 1 gives the states liver, intestine, blood, bile and gut lumen, none with a subcellular
  location. In `final_mapped.json` all of them have `subcellular_location: "cell"`. The SBML then places two
  metabolites in a compartment called "cell".
- Biotin: a state named "extracellular" ends as `<Staphylococcus aureus | location: cell>`. Two of the four biotin
  imports start "in the cell" and end in the cytoplasm.
- Both payloads also hold `__auto_state__` with location "cell".

## Cause (verified by the planner; confirm it yourself first)

- `src/t2pw/curation/audit_json_llm.py`, about lines 1143-1162: every biological state with no
  `subcellular_location` gets an `add` operation with `"value": "cell"` at confidence 0.7.
- `src/t2pw/curation/apply_audit_patch.py`, `_threshold_for_op`: the threshold for an `add` on a
  `subcellular_location` path is 0.70. So 0.7 is always accepted.
- The state's lineage records the stage as `audit_repair`, but nothing machine-readable says "this place is a
  default, the paper did not state it".
- Two more defaults of the same kind: `fallback_location = "cell"` in `src/t2pw/curation/gap_resolver.py` (about
  line 2877) and `auto_location_name = "cell"` in `ensure_autostates`,
  `src/t2pw/pipeline/process_normalizer.py` (about line 3169).

The default exists because the PWML format wants a subcellular location on every state. That is a PWML need. It
must not decide what our drawing and SBML show.

## Required behaviour

1. The audit does not add "cell" to a state that already says where it is by other means:
   - it has a tissue or a cell type; or
   - its own name, with a trailing " state" removed, is the name of a location or tissue the payload lists
     (`entities.subcellular_locations`, `entities.tissues`). In that case the state's place is that entry, labelled
     as taken from its name. "extracellular" must end as extracellular.
2. Where a default "cell" is still written (a state that says nothing but its species; `__auto_state__`; the gap
   resolver's fallback), the state carries a machine-readable marker that the location is a default and not from the
   paper. Choose one field name, use it in all three places, and document it in your RESULT doc: tasks OQ-50, OQ-60
   and OQ-70 read it.
3. The PWML export still runs. If the PWML writer needs a location on a state you no longer default, give it one
   inside the export path, not in the payload. Show that the PWML export of the four study runs still succeeds or
   fails exactly as before.
4. No stated location is ever changed.

## Check

- `tests/test_oq_12_state_defaults.py`: a state with only a tissue gets no "cell"; a state named "extracellular"
  resolves to the extracellular location; a state with nothing gets the default and the marker; a stated location is
  untouched.
- This code runs inside the live audit. Test the deterministic function directly; do not run the LLM audit.
- Name the existing audit, gap-resolver and normalizer tests to run.

## Boundary

`src/t2pw/curation/audit_json_llm.py`, `src/t2pw/curation/apply_audit_patch.py`,
`src/t2pw/curation/gap_resolver.py` (the marker only), `src/t2pw/pipeline/process_normalizer.py`
(`ensure_autostates`, the marker only), `tests/test_oq_12_*.py`. Task OQ-20 edits `drop_process_orphan_proteins`
in `process_normalizer.py`: keep your diff local.

## Not yours

Saved runs already have "cell" written into them. Treating that old "cell" as a default when drawing is task OQ-50.
Merging states that name the same place is OQ-50.
