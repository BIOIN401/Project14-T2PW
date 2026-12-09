# OQ-10 (Sonnet): transporters are deleted because their role defaults to "catalyst"

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F6 in `docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-10`, branch `oq/OQ-10-transporter-role`. Scratch `C:/t/vis-runs/scratch/oq/OQ-10/`.

## Defect

The biotin paper says "biotin can be transported by the ECF-type transporter BioY". Stage 1 extracts four import
steps, each with `"transporters": [{"protein": "BioY", ...}]`. In `final_mapped.json` every transport has an empty
transporter list and BioY is gone from the entities. The drawing and the SBML show imports that nothing carries.

## Cause (verified by the planner; confirm it yourself first)

In `src/t2pw/mapping/map_ids.py`:

- `_reaction_actor_name_and_type` (about line 7992) defaults a missing role to `"catalyst"`:
  `role = _canonical_name(str(row.get("role") or "catalyst")).lower() or "catalyst"`.
- The transport loop (about line 10148) calls that helper for each row of `transport["transporters"]`.
- The role check (about lines 9668-9690) accepts for a transporter only
  `{"", "transporter", "carrier", "pump", "translocator", "permease", "transport"}`. `"catalyst"` is refused with
  `declared_role_is_not_a_transporter_claim`, and the row is quarantined and never appended.
- Evidence: grep `declared_role_is_not_a_transporter_claim` in the biotin run's `final_mapped.json`. It shows
  `"declared_role": "catalyst"` at pointer `/processes/transports/0/transporters/0`.

Stage 1 never writes a `role` on a transporter row, so every transporter the paper states is lost this way.

## Required behaviour

- A row in a transport's `transporters` list with no stated role is a transporter claim.
- A row that states a role outside the transporter words is still refused, as now.
- Reaction enzymes behave exactly as before.

Fix it where all callers route through. `"role": role or "catalyst"` also appears near lines 8913, 8935, 9083, 9953
and 10094: check each for a transport context and say in your RESULT doc which ones you changed and which you left,
with the reason.

## Check

- A test in `tests/test_oq_10_transporter_role.py` at the lowest level that needs no database: a transport whose
  transporter row has no role keeps the row; one that declares `"catalyst"` is still refused; a reaction enzyme with
  no role is still a catalyst.
- Run the existing mapping tests that cover this code and name them in your report.
- This code runs before the freeze, so a replay of a saved `final_mapped.json` cannot show the fix. Say so. The live
  runs at the end of the night (OQ-80) confirm it on the real paper.

## Known follow-on (not yours)

Once BioY survives mapping it may still be dropped later because it has no database identifier (finding F8). Task
OQ-20 owns that. If you see it happen in a test, record it and stop there.

## Boundary

`src/t2pw/mapping/map_ids.py` (the role default and its transport callers only), `tests/test_oq_10_*.py`.
Task OQ-14 edits `_apply_full_name` in the same file at the same time: keep your diff local, do not reformat.
