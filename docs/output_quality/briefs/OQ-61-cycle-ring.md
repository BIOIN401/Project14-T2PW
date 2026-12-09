# OQ-61 (Sonnet, high effort): draw a closed cycle as a ring

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F11 in `docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-61`, branch `oq/OQ-61-cycle-ring`, cut after OQ-60 is merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-61/`.

**This task ships with the rest.** The product owner wants every task of the track done, this one included. What
keeps it safe is not leaving it out, but requirement 4 below: the ring is one more candidate layout, used for a
pathway only when it scores no worse, so no other pathway can get worse. Build it properly and prove that.

## Defect

A biologist expects the urea cycle as a ring. Today a cycle is laid out as a chain with one long return arrow. A
scout found no ring or loop layout in `render.py`; cycles are only broken for layering (about line 502), and
`return_steps` (about 431-450) detects reverse pairs.

## Required behaviour

1. **Detect** a closed loop in the main-molecule graph of a pathway: at least four steps, each step's main product
   is the next step's main substrate, and the last returns to the first. Transports count as steps. After OQ-41 and
   OQ-42 the urea cycle is such a loop across the mitochondrial matrix and the cytosol.
2. **Lay it out** as a ring (a rounded rectangle is fine): steps in order around it, direction consistent, side
   molecules on the outside, enzymes beside their step. When the loop crosses a compartment border, the ring spans
   the two boxes and the transports sit on the border.
3. **Branches off the ring** (nitric oxide synthesis, polyamine synthesis in the urea paper) leave it outward.
4. **Only when it is better.** The ring layout is one more candidate in the existing choice among layouts
   (`_draw` in `src/t2pw/vision/diagram/__init__.py` scores every style and keeps the best). It is chosen only when
   its score is no worse on crossings and backward arrows than the best current layout. A pathway with no loop is
   byte-identical to before.

## Check

- `tests/test_oq_61_*.py`: loop detection on small graphs (a loop, a chain, a loop with a branch, two loops); a
  pathway with no loop renders byte-identical.
- The urea cycle from the latest replayed payload: PNG before and after. Read both. The ring must read as a cycle
  at a glance, with fewer crossings than the chain.
- The other three study pathways and the nine showcase pathways: byte-identical unless they contain a loop; any
  that changes is listed with before and after numbers. (The ceramide pathway has a real salvage cycle: check it.)
- selfcheck passes; every SBML glyph is still placed.

## Boundary

`src/t2pw/vision/diagram/render.py`, `src/t2pw/vision/diagram/__init__.py`,
`src/t2pw/vision/diagram/selfcheck.py`, `tests/test_oq_61_*.py`.
