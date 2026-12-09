# OQ-13 (Sonnet): the drawing drops modifiers, repeats transports and hides regulation

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F11 and decision D-OQ3 in
`docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-13`, branch `oq/OQ-13-drawing-modifiers`. Scratch `C:/t/vis-runs/scratch/oq/OQ-13/`.

## Three defects, one task

### 1. A modifier that is not a catalyst is silently dropped

Verified: `src/t2pw/vision/drawing_model.py`, about lines 319-325. A reaction modifier whose role is not `""`,
`catalyst` or `enzyme` only increments `report["modifiers_not_drawn"]` and is skipped. The comment says a later
phase would draw it as an interaction; that never happened. That count is not even written into the drawing's
metadata.

Required: an activator or inhibitor stated on a reaction is drawn as a regulation link onto that reaction's step,
with the same look as a regulation interaction of that kind. Any other role is drawn as a labelled modifier. Nothing
that the payload states about a step is dropped without appearing in the drawing's named hidden list.

### 2. Identical transports are drawn once each

Verified for reactions, scout-reported for transports: `src/t2pw/vision/diagram/render.py`, about lines 286-306,
merges identical reactions into one step with an "xN in data" note. Transports (about lines 344-379) have no merge
path; they only get a "same as T2" badge. Biotin shows one import four times.

Required: transports with the same cargo, the same from-place and the same to-place are one drawn step. Their
transporters are all kept on it. It carries the same "xN in data" note reactions get. The data is not changed.

### 3. Regulation is hidden by default (decision D-OQ3)

Verified: `hide_regulation` in `render.py` (about line 2531) moves every regulation link out of the default view.

Required: when a pathway has 12 or fewer regulation links, they are drawn by default and the toggle hides them.
Above 12, today's behaviour stays: hidden, with the count and the toggle. One constant, `REG_DEFAULT_MAX = 12`.
A regulator that only exists for a hidden link stays hidden with it, as now.

## Keep true

- `src/t2pw/vision/diagram/selfcheck.py` must describe the new drawing: update it so it checks that reaction
  modifiers are drawn, that merged transports carry their note and all their transporters, and that the default
  visibility matches the rule.
- The SBML layout takes its coordinates from the drawing (`clean_model/export/sbml_layout.py`). After merging
  transports, every SBML transport reaction must still get a glyph. Check `reactions_without_glyph` on the four study
  pathways before and after. If the layout needs a change to cope, make the smallest one and say so.
- The nine showcase pathways must not get worse on crossings, backward arrows, overlaps or selfcheck. Showing
  regulation will add links and may add crossings: report the numbers per pathway. If a pathway gets worse, say which
  and why; the reviewer decides whether the reason holds.

## Check

- `tests/test_oq_13_drawing.py`: one test per defect, on small hand-made payloads.
- Existing tests that assert regulation is hidden by default will fail. Update only those assertions, to the new
  rule, and list each one with its old and new assertion.
- Quick renders of the four study pathways, all styles, before and after. Look at the PNGs.

## Boundary

`src/t2pw/vision/drawing_model.py` (the reaction-modifier handling only), `src/t2pw/vision/diagram/render.py`,
`src/t2pw/vision/diagram/selfcheck.py`, `src/t2pw/vision/diagram/diagram.css`,
`src/t2pw/clean_model/export/sbml_layout.py` (only if item "Keep true" 2 forces it), `tests/test_oq_13_*.py`,
existing `tests/test_vision_*.py` assertions as described.
Do not change how states are grouped into regions, how entities are merged, or how a step's place is chosen: task
OQ-50 rebuilds those next.
