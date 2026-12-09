# OQ-42 (Sonnet): a molecule changes place with no transport

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F9 in `docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-42`, branch `oq/OQ-42-compartment-gaps`, cut after OQ-41 and OQ-50 are merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-42/`.

## Defect

The urea cycle is drawn open. Arginase makes ornithine in the cytosol; ornithine carbamoyltransferase uses
ornithine in the mitochondrial matrix; nothing carries it across. The paper states the citrulline export and never
mentions ornithine's return. A reader sees a cycle that does not close.

## Required behaviour

A stage `close_compartment_gaps(payload, ctx) -> report`, registered after `consolidate_reactions`.

1. **Find gaps.** A gap is a molecule that one step of the pathway produces in place Q and another step consumes in
   place P, with P different from Q, and no transport of that molecule from Q to P. Use the place rule of task OQ-50,
   not state names.
2. **Close a gap only when it is the single, unambiguous reading:**
   - P and Q are places of the same cell (two compartments of one cell type, or one cell and its surroundings).
     Never across two cell types or two tissues: that is a physiological route the paper must state.
   - The molecule is not a side molecule (ATP, water and the like are everywhere; use the currency lists).
   - There is exactly one producing place and one consuming place for the gap.
3. **What is added:** one transport of that molecule from Q to P, with no transporter, labelled as inferred, with
   the basis "made in Q by <step>, used in P by <step>, no transport stated". It carries no evidence quote, because
   the paper has none.
4. **Everything else is reported, not closed:** each gap that fails a condition of item 2 is listed with the reason.
5. Idempotent. Never raises. Adds nothing when there is no gap.

Do not look up transporter proteins in this task. If time allows after everything else is done, note in your RESULT
doc how a transporter could be taken from a database record with an accession (decision D-OQ1 would allow it) and
what it would cost.

## Check

- `tests/test_oq_42_*.py`: a matrix/cytosol gap is closed and labelled; a gap across two cell types is reported and
  not closed; a side molecule is ignored; a stated transport means no gap; idempotence.
- Replay the four study runs. Report every gap found and what was done with it. Urea cycle: the ornithine gap is
  closed and the cycle is connected end to end. Check each inferred transport against
  `docs/output_quality/reference/<slug>.json`: an inferred transport that the reference contradicts is a defect.
- The kit's "no molecule changes place without a transport" invariant passes on all four, counting reported gaps as
  open items, not as passes.

## Boundary

A new stage in `src/t2pw/service/final_payload_reactions.py` or a sibling module beside it, one registration line
in `src/t2pw/service/final_payload_stages.py`, `tests/test_oq_42_*.py`.

## Not yours

How an inferred transport looks (OQ-60, OQ-70). They read your label, so write its exact field and value in your
RESULT doc.
