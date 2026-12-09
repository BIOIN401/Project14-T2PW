# OQ-41 (Sonnet, high effort): one step per real step

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Findings F2 and F3 and design A in
`docs/output_quality/PLAN.md`. You built OQ-40; this continues in the same module.
Worktree `C:/t/oq/OQ-41`, branch `oq/OQ-41-consolidation`, cut after OQ-40 is merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-41/`.

## Defect

After extraction and mapping a pathway still holds several versions of the same step, and wrong versions beside
right ones. From the four study runs' `final_mapped.json`:

| pathway | what is there |
|---|---|
| urea cycle | CPS1 three times, OTC three times, arginase three times, under three state names |
| urea cycle | "citrulline => arginine (ASS1)" and "citrulline => arginine + fumarate (ASS1 and ASL)" beside the correct "citrulline + aspartate + ATP => argininosuccinate + AMP + PPi" and "argininosuccinate => arginine + fumarate" |
| urea cycle | "arginine => fumarate (ASL)": substrate and product are both products of the real reaction |
| urea cycle | "OTC reaction" catalysed by OTC and CPS1; one CPS1 copy outputs "ADP + AMP" |
| biotin | every step twice; one import four times |
| irinotecan | CES2 conversion twice; APC oxidation twice with CYP3A4 on both |
| artemisinin | "amorpha-4,11-diene => artemisinic aldehyde (CYP71AV1)" beside the two steps it lumps; one step in both directions |

The drawing shows these as "x2 in data" and "same as" badges, a cycle drawn twice, and extra arrows.

## Cause (scout-reported; confirm first)

- Dedup after Stage 1 keys on the exact spelling of inputs, outputs and state
  (`src/t2pw/pipeline/process_normalizer.py`, `dedupe_processes`, about lines 4117-4263).
- `src/t2pw/service/final_payload_merge.py` `_merge_reactions` (about 523-589) merges only copies whose sides,
  state, direction and flags all agree, and `_merge_copies` (about 591-621) unions their enzymes.
- Nothing knows that two differently written reactions are the same chemistry. After OQ-40, the anchor does.

## Required behaviour

A stage `consolidate_reactions(payload, ctx) -> report`, registered after `anchor_reactions`.

1. **Same anchor, same place: one step.** Reactions with the same Rhea id in the same place become one. Its stated
   participants are the union of the copies' stated participants. Its evidence keeps every copy's quote. Its name is
   the most specific copy's name.
2. **Not anchored, same chemistry, same place: one step.** Reactions with the same main participants on each side
   (by `same_molecule` from OQ-40) in the same place become one.
3. **Enzymes on a merged step.** An enzyme is kept if at least one merged copy's own evidence quote names it for
   this step. Enzymes of the same class (same EC to the third level, or both without an EC) are alternatives:
   mark them so the drawing can say "or" (CES1 and CES2; ARG1 and ARG2). An enzyme whose EC differs from the
   anchor's at the first three levels is not a catalyst of this step: move it to the step's `flags` as
   `enzyme_mismatch` with both EC numbers (CPS1 on the OTC step).
4. **A lumped step is replaced by its parts.** A reaction A => C is lumped when the payload holds A => B and B => C
   in the same place and the lumped reaction's enzymes are among theirs. Remove it and record it. If the parts are
   missing, keep it and flag it.
5. **A variant that contradicts its enzyme's anchor.** If a reaction is not anchored, but its enzyme anchors another
   reaction in the same place whose equation has this reaction's substrate and product on the same side, the
   variant is wrong. Remove it and record it. If no correct copy exists, keep it and flag it.
6. **A stated participant the anchor rules out** (the "ADP + AMP" copy): after a merge, a paper-only participant of
   one copy that the anchor does not have and the other copies do not state is moved to `flags`, not kept as a
   product.
7. **Transports** with the same cargo, from-place and to-place become one; transporters are unioned.
8. **A step stated in both directions** is one reversible step only if the paper states it as reversible. Otherwise
   both stay and are flagged for review.

"Same place" must mean the same real place, not the same state name. Task OQ-50 adds the state merge that makes
"mitochondrial matrix state" and "hepatocyte mitochondrial matrix" one. Its stage is registered before yours. Until
it lands, compare places with the existing place function in `src/t2pw/vision/locations.py` and report which
duplicates survive only because their states have not merged yet.

**Nothing disappears silently.** Every removed or merged row goes into the report with what it was, what it was
merged into or why it was removed, and its evidence quote. Every reference to a removed row is rewritten. The
existing `merge_states_and_duplicates` shows the project's pattern for this; follow it.

Idempotent. Never raises. With no anchors at all (offline, empty cache) it still does items 2, 7 and 8, so check
what that does to the golden tests: if any golden-seam test changes, stop and report it to the orchestrator. Do not
edit the test.

## Check

- `tests/test_oq_41_*.py`: one test per numbered item, on small hand-made payloads, including "nothing is removed
  without a report entry" and idempotence.
- Replay the four study runs through the seam. Report per pathway: steps before and after; every removal and merge
  with its reason; enzymes flagged; and the score against `docs/output_quality/reference/<slug>.json`. The gates:
  the step list equals the reference's step list for the paper-stated tier, and **no correct step is removed**.
  Compare each removed row against the reference by hand and say so.
- The kit's duplicate-step invariant passes on all four.

## Boundary

`src/t2pw/service/final_payload_reactions.py`, `src/t2pw/service/final_payload_merge.py` (reaction and transport
merge only; states belong to OQ-50), one registration line in `src/t2pw/service/final_payload_stages.py`,
`tests/test_oq_41_*.py`.

## Not yours

Merging entities ("artemisinol" and "artemisinic alcohol" are one molecule) and merging states: OQ-50. Inferring
missing transports: OQ-42.
