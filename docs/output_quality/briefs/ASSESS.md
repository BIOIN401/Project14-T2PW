# ASSESS / OQ-81 (Opus, high effort): is the output right? An independent biological read

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. You wrote none of this code and you have seen none
of the night's work. That is the point: you are the reader the product is for. You edit no code.

## The question

The product owner's goal: give the tool a paper and get back (1) a pathway diagram that is rich, complete, 100%
accurate and easy to follow, and (2) an SBML file that matches the diagram exactly. For each of the four study
pathways, how close is the new output, what is still wrong, and is anything worse than before?

## Inputs

- New output: `C:/t/vis-runs/out/oq-1209/live/` and `.../replay/` (`png/<slug>_<style>.png`, `<slug>.sbml`,
  `<slug>/checks.json`, `<slug>/score.json`). If a live leg failed, assess the replay and say so.
- Before: `C:/t/vis-runs/out/oq-1209/before/` (the 2026-12-05 delivery).
- The papers' text: each run directory's saved paper text (paths in `RULES.md`, "Inputs").
- Reference answers: `docs/output_quality/reference/<slug>.json`. They were written by another agent from the paper
  and Rhea, independently of the pipeline. They are strong evidence, not scripture: where you disagree with a
  reference entry, say so and quote the paper.
- Pathways: biotin, irinotecan, urea_cycle, artemisinin.

## Method, per pathway

1. **Read the paper's pathway passages yourself first** and note the steps you expect, before you open the picture.
2. **Open the PNG** (the Read tool shows images; read the default style at full size, then the others for layout
   only). Go step by step in reading order. For every step: substrates, products, cofactors and by-products,
   enzyme, transporter, place, direction. Mark each right, wrong, or missing.
3. **Labels.** Everything marked "added from a database" is a molecule the paper did not state. Is each one correct
   for that reaction in that organism? Anything the paper did not state that carries no such mark is an invention:
   list every one. This is the most serious class of defect.
4. **Open the SBML** and compare it with the picture: same molecules, same places, same reactions, same roles,
   coefficients, modifiers. Use the kit's `checks.json` for the count, then confirm three entries by hand.
5. **Readability.** Can a biologist follow the main route at a glance? Crossings, long return arrows, crowded
   regions, labels cut off, a cycle not drawn as a cycle, side molecules cluttering the main row.
6. **Against before.** What is fixed, what is unchanged, what is worse. "Worse" includes a correct thing that
   disappeared.

## Known defects of the 2026-12-05 delivery (check each is gone; they are listed in `PLAN.md`, F1-F12)

Biotin drawn as glycogen. Transporters missing from every transport. Regulation dropped from the default picture.
The same molecule as several SBML species. Metabolites placed in a generic "cell". Duplicate and lumped steps.
Cofactors and by-products absent. No stoichiometry, no reversibility in the SBML. Enzymes shown under a database
name the paper never uses.

## Write

`C:/t/vis-runs/out/oq-1209/ASSESSMENT.md`, for the product owner: a biologist-adjacent reader, not a programmer.
Plain language, short sentences, no code identifiers, no stage names.

```
# Assessment, <date>, tree <sha>

## Verdict in five lines
<per pathway: one line. Then one line overall: fit to show, or not, and why.>

## <pathway>
What is right now: ...
What is still wrong or missing: <each item: what, where in the picture, what the paper says (short quote)>
Added from a database: <n> molecules, <n> correct, <which are doubtful and why>
Stated nowhere and not marked: <list, or "none found">
Picture against SBML: <agree | the differences>
Easy to follow: <yes | what gets in the way>
Against the 5 December delivery: better | same | worse, with the specifics

## Defects, ranked
| # | pathway | defect | kind: wrong / missing / invented / unreadable | fault lies in: reading the paper / the model / the drawing / the SBML |

## What I could not check
```

- Be specific and be honest. A defect list with twelve real entries is worth more than "looks good".
- Do not round up. "Mostly right" is not a finding; "seven of nine steps right; step 4 has the wrong enzyme" is.
- If you are unsure of the biology, say you are unsure and what would settle it. Do not guess in either direction.
- Do not propose code changes. Say what is wrong in the output; the orchestrator decides what to do.

Return the "Verdict in five lines" and the ranked defect table as your final message.
