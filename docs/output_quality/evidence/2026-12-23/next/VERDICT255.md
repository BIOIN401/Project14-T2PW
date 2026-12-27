# Verdict, jobs 252 and 255: REQUEST CHANGES

Diff 02de51c2...slim/fetch-j255 (head aa2e0585, merge base f563e1c4). Labels are AI-made. The readers' folders were not opened. M3 and M4 are not judged.

The drawing itself is sound: every confirmed step is there once with every molecule. The words added around it are not. They state something false or meaningless on 10 of the
77 pool rows, and the one changed line in description.md turns a right start molecule into a wrong one on a real run.

## Blocking

### B1. "Shares no main molecule with the steps drawn above" contradicts the boxes. `out/overview.py:80-82, 100`
`meets()` ignores every currency molecule, also when that molecule is the chain's own box. `ends()` and `chains()` do put currency in a box when nothing else is there.
- Pool of 77: 55 such notes. 6 are false, in 3 rows (1, 1 and 4 pieces). The 6 pieces hold 19 steps.
  - g_89: R29 has AMP as its box. So has R27 above it.
  - pb36_6, pyrimidine metabolism: 4 pieces (9, 5, 2 and 1 steps). UMP, UDP, CDP, UTP, CTP and CMP are the pathway there. The 9-step chain is fed by UMP, which R27 of the main route makes.
  - g_80: R7. FAD and FMN stand in the boxes of R3 and R4.
- 104 rows outside the pool (67 with a picture): 62 notes, 10 false, in 3 rows (g_47, p_5 5 pieces, p_6 4 pieces).
- 13 more pool notes have their box in a LATER piece. Those are true as worded ("drawn above"), and the later piece says where it joins, except in g_80 (R7, above).
- Does it block: yes. A reader who trusts the note takes the pathway to be in pieces when it is not. That is the one thing the note is for.
- Smallest repair, tried in a scratch copy: in `mols()` a molecule also counts when it is one of this chain's boxes (`i in ms or ...the rule there is now`), read from all
  participants of the step. 2 lines more. False notes 6 to 0 and 10 to 0. g_89 R29 then says "AMP, also used in R27".

### B2. Lines about the molecule "named in the title" are false or meaningless. `out/overview.py:107-116`
Pool of 77: 9 rows carry such a line. 3 are right, 6 are not.
| Row | Line | Record in pathway.json | Label |
|---|---|---|---|
| j222 g_77, p3 g_77 (2 rows) | no confirmed step makes or uses allantoin | R20 makes S-allantoin, R6 uses it, both confirmed; S-allantoin stands in a box | wrong |
| s_kdo | none makes or uses CMP-Kdo | R11, confirmed, makes the compound whose synonym list holds "CMP-KDO" | wrong |
| s_cysteine | none makes or uses D-Cysteine, "named in the title" | title is Cysteine metabolism | wrong, the title does not name it |
| g_6 | the same for D-Proline | title is Proline biosynthesis; R63 makes proline | wrong, the same |
| p_2 | none makes or uses "gluconeogenesis" | a compound with the name of the process | meaningless |
| g_14 dodecanoic acid, g_29 benzyl alcohol, g_78 melibiose | | R34 dashed; R1 and R2 only use it; R1 gives it | right |

Outside the pool: 6 lines, 2 wrong (p_10 D-Lysine; s_galactose says no step uses galactose while D-Galactose stands in 8 boxes).
- g_9, Serine biosynthesis (row 11 of the readers' list): the only marked box is D-Serine, "product named in the title". The product is there as "Ser" (R3), unmarked. Wrong mark.
- Cause: `target_ids()` drops a leading D- and looks at the name only. It was made for keeping molecules, not for telling a reader what is absent.
- Smallest repair, tried in scratch, about 6 lines, no names: leave out a target whose name starts with D- when the title does not say D-; leave out a target that has the
  whole title as its name; say nothing when the name stands as whole words in the name or a synonym of a molecule at a confirmed step.
  All 8 wrong lines and the D-Serine mark go. The 3 right pool lines stay. Outside the pool 3 of the 4 right ones stay (g_90 D-Galactose goes silent).

### B3. description.md now names the cofactor as the start. `out/describe.py:234-235`
`organic()` falls back to any participant with carbon (`overview.py:69`), carriers included.
- Real run s_sulfate, "Sulfate and sulfite metabolism": was "starts from Sulfate", now "starts from ATP".
- Literal cases, same function: nitrate + NADH, "starts from nitrate and NADH" becomes "starts from NADH ... ends in NAD+"; sulfate to sulfite, "ends in sulfite and AMP" becomes "ends in AMP".
- 19 glance sentences change over 181 rows: 7 pool, 12 outside. 17 lose only water, H+, peroxide, phosphate or the like (right). w04 is one of these.
  s_aba also loses a participant that has no usable name (harmless). s_sulfate is wrong.
- Smallest repair, tried in scratch: call `ends(t, x)` in place of `organic(t, t.real(t.main(x)), x)`. The sulfate row is right again. Besides that only s_omega3 moves: ATP leaves its two starts (better).

With the three repairs in the scratch copy the job's unit tests pass. One test in test_lookups.py fails there. It fails the same way in an unpatched archive of f563e1c4, so it is the scratch copy and not the repair.

## Notes, not blocking
- N1. `meets()` says "made in T1" for a transport (`overview.py:87, 98`): two moves of one molecule give "from beta, made in R1, T1". Literal case only, 0 in 181 rows. Leave transports out of `made` and `used`, or say "moved at".
- N2. "start named in the title" (`:112`) reads wrong under a synthesis title, and is false when a dashed step in the picture makes the molecule (literal case). "named in the title" for every box is always true and shorter.
- N3. `ends()`: when a side holds only currency, carbon decides. Nitrite + NADH to ammonia + NAD+ ends in the box NAD+ (literal case). Not looked for in real rows.
- N4. `_spans()` needs ids like r12. Another form raises, and `draw()` then reports "overview not written". Not silent. 0 in 181 rows.
- N5. The "also made in" line gets long for ADP and L-Glutamate (longest note 400 characters).

## The six questions
1. M1: 77 of 77 (the coder's check on my own drawings), and by my own count each confirmed step once on 144 pictures. M2: same bytes for pathway.json, SBML and pathway.svg on 7 rows, 6 of them not in the coder's list.
   False sentences: B1, B2. "Made in", "used in", "goes in at": 1111 claims read back against the files, 0 false (7 hits of my script are names wrapped at a hyphen). Cycles: 1 in 144, true (R43 gives oxaloacetate, R39 takes it).
   M5 as the coder ran it cannot see B1 or B2: `notes.py` uses the same helpers as the code (`t.main`, `t.currency`, `t.targets`).
2. "synthesis" is a plain word search, no names. Degradation, metabolism and pathway give the neutral "named in the title". Photosynthesis, "X biosynthesis from Y", "regulation of X synthesis" have no target, so nothing is said.
   Gluconeogenesis: see B2. The fault is in the choice of the molecule, not in the word rule.
3. No formula: left as it is. 0 or 1 confirmed step: no picture. 2 transports and no reaction: drawn. Main route all dashed: drawn dashed, the caption counts it, other steps follow. Both-way steps: right. No compound entries: ids are shown. Carriers: B1, B3, N3.
4. What can go, by reading, about 12 lines: fold `organic` into `ends` once describe.py calls `ends` (6); one wording for the mark (3, see N2);
   `known` in `svg()`, since `t.place(None)` already says "a place not known" (1); shorter file docstring (2).
   The repairs add 8 lines (401 in scratch), so the cuts are needed to stay under 400. If not enough, `named` and `meets` belong in a file of their own.
5. Yes. A file with no stored route draws as "Confirmed steps" chains. Nothing is written to pathway.json or the SBML.
6. The README line is right. pathway.html holds the chain picture once, above the full map, on 7 of 7.

## Counts
- Pathway steps gained 0, lost 0. The model, pathway.json and SBML do not change, so there is no step to label.
- Lines against the merge base: t2pw_slim +178 -52 (overview.py 268 to 393), tests +64 -14, README +1 -1.
- Unit tests on the branch: 712 passed, 0 surviving processes. No t2pw import, no environment read, no mocks, no file over 400, no names or ids in the rules.
- Times: 77 pictures in under 3 s. The 3 big ones are 3712, 3175 and 4584 px high.

## Against the reports
Agree: M1, M2, M6, 712 tests, line counts, 7 changed descriptions in the pool. RESULT255 names the gluconeogenesis line itself.
Left out: the 6 false notes, allantoin, CMP-Kdo, the D- forms, D-Serine, and that `organic()` can put a carrier in description.md. RESULT255 says "0 faults on the 77". RESULT252 says only that water and peroxide leave the sentence, which is true of the pool alone.

## Not checked
M3, M4 and all pictures in the read folders. I read the SVG by code and did not look at one by eye. The live site. A live run. Hold rows. The tests on the merged tree (a trial merge with 02de51c2 has no conflict).

## For the main session
B1 and B2 change words on pictures the readers have seen (g_89 is row 03, g_9 row 11, pb36_6 row 15). Whether the M3 and M4 readings still count after the repair is not mine to decide.

Scripts and output: `scan.py`, `scan_other.py`, `lit.py`, `desc.py`, `m2.py`, `dump.py`, `check_mine.py`, `patch.py`, `patch2.py`, scratch copy `fix/`, all in C:/t/slimfetch/j255rev.
