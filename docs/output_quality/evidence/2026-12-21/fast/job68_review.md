# Job 68 review: APPROVE WITH CONDITIONS (b4838af7 against ef789907)

Measured by me: both replays match the coder's output line for line. pb36 tuning found +3, extra -4. Scored 32 found -1, extra 0.
Unit tests 359 passed, 0 survivors. Lines: t2pw_slim +40 -12, tests +17 -4. No names or ids in the code.
Solid turns on the 55 rows, my reading (enzyme and pathway, no page looked up): 23 right, 1 wrong (R00943).

## Condition before merge
1. MEDIUM, `build/orient.py:104`. The module vote skips the EC filter the arrow vote has at `:93`, so another enzyme's module can turn a step.
   Case: "Pyruvate metabolism", human. Solid R00431 (PEP carboxykinase, EC 4.1.1.32) is turned to PEP + CO2 -> oxaloacetate. The votes come
   from C4 and CAM plant modules (M00172, M00168) through R00341 (4.1.1.49) and R00345 (4.1.1.31), which the step also cites.
   Fix: filter `ecs` once at the top of `_verdict` and use it for both votes. Tried in variants.py: R00431 stays right, all 55 rows and
   13 other names are unchanged. `tests/unit/test_orient.py:37` asserts the fault (R02394 is the other EC's reaction): use R02391 there.

## Findings that do not block
2. MEDIUM, `orient.py:60`. Modules of other organisms vote. Human "Alanine, aspartate and glutamate metabolism": solid R00243 (NAD glutamate
   dehydrogenase) is turned to make glutamate by M00740, a cycle KEGG does not list for human. Keeping only the organism's modules
   (link/module/hsa, one request) scores the same on the 55 rows and stops this, but also loses about 4 right solid turns
   (R03045, R00945 and R01900 in E. coli, R05085). Not clearly better: record it as a limit in A49.
3. LOW, R00943 folate. We are wrong: KEGG's C1 modules are a cycle written from THF back to THF. The human cytosol enzyme makes 10-formyl-THF.
   A ligase guard (EC 6 makes no ATP) would break succinyl-CoA synthetase, so accept it and count it as wrong.
4. LOW, pb4 R01056. The report says no backwards step has Reactome evidence. This one cites R-HSA-177784, which runs the old way. Reactome
   also holds the turned way (R-HSA-71306) and the two are merged, so the result is right.
5. LOW, `orient.py:61`. If only KGML fails, modules still turn steps while the note says the map's steps were not turned.

## Points asked
- R04209: we are right (purine synthesis adds the CO2); the gold is written backwards.
- Own names, 36 framed on empty pathways: 58 solid turns, 2 wrong (R00431, R00243), 2 cannot say (R00342, R01361). Fatty acid degradation and
  biosynthesis both come out right, 14 each. Degradation names were safe: only an own map of the same kind goes solid. "Ketone body degradation"
  gives no steps. Gluconeogenesis takes its own module and is not turned.
- 112 saved runs, 100 of them plants from older code: 4 solid turns, all right.
- Order holds: paper, arrow, module, chemistry, route. NEVER_SOLID and REVERSED steps never enter. Connect, split and the between check run
  before orient, as before. off_route gives the same result on all rows. Rhea fill and SBML were not rerun.
- KEGG down: no turn, two warnings per map. KGML alone down: no turn that a normal run would not make, on 5 maps. Extra calls: 4 to 16 per map, cached.
- Part C on row 3: confirmed, found 6 -> 9, extra 5 -> 15. None of the 14 added solid steps is backwards. It still adds 10 extra for 3 found.
