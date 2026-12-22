# Job 59 review (Opus, independent)

VERDICT: APPROVE WITH CONDITIONS

Branch slim/fetch-j59, base eba30c46, commits 5ac09455 (code, tests) and ffe3cf91 (docs). Diff read directly.

## Lines
- slim/t2pw_slim: +6 -4 (checks/off_route.py +2 -2, out/sbml.py +4 -2).
- slim/tests: +12 -3 (test_off_route.py +3 -3, test_sbml.py +9 -0).
- slim/ERRORS.md: +1 (A42, separate docs commit).
- No pathway names, compound names, reaction ids or row-specific code. "Glycolysis" appears only in a docstring and a test literal.
- off_route.py 83 lines, sbml.py 260 lines (under 400). No import of t2pw. No mocks, no monkeypatch.

## Unit tests
- Through bounded_run: 358 passed in 6.91 s, exit 0, final surviving count 0. Report C:/t/slimfetch/j59rev/unit.json, output unit.out.
- Both new tests fail on the base code (old off_route returned {} for an empty goal; old sbml kept r2 and r3).

## Fix 1: off_route fallback (correct)
- Only the `not goal` guard is removed. With a goal the code path is the same as before.
- With no goal, `route` is the union of the main compounds of solid core steps. Hubs, currency, side and GUARD compounds still join nothing. Neighbour scope, paper-only evidence and summary exclusions are kept.
- Edge cases: all-possible run gives solid empty, returns {}. No core step gives an empty route, returns {}. Core steps whose compounds are all hubs or currency give an empty route, returns {}. A neighbour step whose compounds are all hubs has empty mains and stays.
- Caveat (not a code fault): with no goal, shape.route_scope also returns early, so the model's raw neighbour labels reach off_route. That is by design of the brief.

## Fix 2: SBML null steps (correct, no transport lost)
- Same test as pwml/rules_shape.py reaction_sides (input ref set equals output ref set, or a side empty). Inline is the smaller choice.
- Transports are separate Transport objects (cargo, from_place, to_place) in pw.transports. The new condition touches only pw.reactions. A Reaction has one place and Participant has no place, so a compartment-only difference cannot exist inside a Reaction. No transport is dropped.
- A step the model wrote as kind "reaction" with the same compound on both sides already lost its from/to places in build/merge.py add_step, before SBML. Upstream and older than this job; PWML drops it too.
- The 4 SBML drops in saved runs: plant 23 r3 (PC + DAG on both sides), plant 82 r4 (carotene to carotene: two isomers collapsed into one compound by a lost Greek letter, upstream identity bug), final55 galactose r3, plant 2 r59 (Plant Reactome fill with an empty input). None is a transport.
- Species, compartments and modifiers are built lazily from the filtered list, so nothing used only by a dropped step is left behind.

## Live numbers (checked in C:/t/fast/j59/runs against C:/t/fast/base12/runs)
- pb36 row 1 (Glycolysis): r5 isoleucine to Ace demoted. Not glycolysis. Right.
- pb36 row 15 (PW000141, Steroidogenesis): r2 AMP to adenosine, r3 ATP to adenosine demoted. Purine metabolism, not steroidogenesis. Right. (Own knowledge of the PathBank/SMPDB steroidogenesis map; KEGG not queried.)
- pb36 row 3 (PW000005, Citric acid cycle): r1 glucose to lactate, r5 glucose to glycogen, r6 glycogen to glucose, r9 lactate to acetoacetate, r10 acetoacetate to lactate, r11 3-hydroxybutyrate to lactate demoted. Glycolysis, glycogen and ketone-body steps, none a TCA step. All right. (Own knowledge.)
- Scored rows carotenoid, folate, histamine, pterin, p_9 and plant rows 2, 20, 100: off_route count and possible count unchanged.
- Correction to the brief: plant row 60 is not unchanged. Its name (hydroxyacetic acid) matches no compound, so the fallback demotes r6 succinic semialdehyde to gamma-hydroxybutyrate (GABA shunt). That demotion is right; row 60 is unscored.

## Replay costs (from C:/t/slimfetch/j59/replay*.out, re-run by me for row 4)
- pb36 row 4 (tune, PPP) r14 D-Fru-6P to D-Glc-6P, a gold match, is demoted in replay (found 11 to 10). Cause, reproduced with C:/t/slimfetch/j59rev/row4.py: glucose 6-phosphate is split into four compounds (glucose 6-phosphate, alpha-, beta-, D-Glc-6P) and D-Fru-6P is a hub (HUB 5), so r14's only judged compound is the lone D-Glc-6P copy, which no core step uses. The root cause is the upstream identity split, but this job is what turns it into a lost gold step. Row 4 is not in the live sets, so this is replay only.
- Plant row 11 r1 (acetyl-CoA + malonyl-ACP to beta-ketoacyl-ACP) is the first fatty-acid condensation step and is very likely a wrong demotion (the name, tetradecanoic acid, matches no compound). Unscored.
- Net on scored replay rows: found -1, extras -16. Live fast set: found unchanged, extras -9 (row 1 -1, row 15 -2, row 3 -6).

## Conditions (docs and a checkpoint run, no code change)
1. Add the known costs to A42 (or a new ERRORS row): the row 4 r14 gold loss in replay with its cause (glucose 6-phosphate split into four compounds plus the F6P hub), the likely wrong plant 11 r1 demotion, and the plant 82 carotene isomer collapse found by the SBML count.
2. At the next checkpoint, run pb36 row 4 and the hold10 rows live (cached) on this code and score them before and after. If row 4 loses r14 live, raise the G6P identity split as the next fix rather than adding a special case to off_route.
3. Non-blocking: steps left out of the SBML by the new filter get no note in pathway.json, while off_route demotions do. Acceptable since PWML lists its own drops, but the drawing still shows them solid.
