# Job 253 result (coder, AI-made). Nothing labelled, no picture judged, no model call, KEGG from cache only

## Commits on slim/fetch-j253 (on 02de51c2)
- `668c3f29` part 1. `106aabf5` part 2, on top of part 1.
- Part 1 merges alone. Cherry-picking part 2 alone conflicts (adjacent lines in render.py, vendor/__init__.py, the test file).
  `part2_alone.patch` is part 2 written on 02de51c2: `git apply -p2 --ignore-whitespace` applies there.
- Lines: part 1 `t2pw_slim/` +20 -5, tests +30. Part 2 `t2pw_slim/` +59 -3, tests +34. Brief guessed about 8 and 35.
  `out/drawing.py` is now 400 lines, at the limit.

## Cause (part 1), `fault.py` on the base tree, `fault.txt`
- `vendor/currency.py is_subject`: substring of the title. `is_subject("pi", "... 5'-phosphate ...")` and ("ppi", "Geranyl diphosphate") were True.
- `vendor/diagram/render.py` `cur()`: `not sideall[side]` keeps a side made only of currency big, water and phosphate too.
- Over the 81 rows of RANK pools A to E, drawn steps only: 17 rows, 46 big water/H+/Pi/PPi links. Rows with "phosphate" as title subject: g_62, line 08 (Pentose phosphate).
- After part 1, 6 stay big (`why_p1.txt`): 3 transport cargo (line 04), 3 with no carbon beside them (g_43, line 30). Cargo is kept on purpose.
- Only caller of `is_subject`: render.py `ent_family`. It is drawing only.

## What was built
- Part 1: water, H+, Pi, PPi are a title's subject only at the start of the title or after punctuation, "of" or "and". Small while a
  molecule with carbon (by formula, else by family) is on that side. Overrides the "made here, used there" rule; not transport cargo.
- Part 2: `build/orient.py map_drawn` stores `run["map_drawn"]` = {step: KEGG compounds the map draws}. Map = the step note's map, else
  the maps its reaction record lists. A failed lookup gives that step no entry. `out/drawing.py _off_map` marks participants;
  `render.py` makes them small only while the side keeps a big one. Kept big: title molecule, joins between confirmed steps
  (`route._links`), the two ends of each told route, transport cargo, currency links.

## Marks (counts)
| | Part 1 vs loop, 81 rows | Part 2 on part 1, 81 rows | Part 2 alone vs loop |
|---|---|---|---|
| M1 joins lost (`route._links` pairs of confirmed steps) | 0 | 0 | 0 |
| M2 told route molecules made small | 0 | 0 | 0 |
| M6 SBML bytes, steps, status | 0 | 0 (also orient() base against new: 0 files differ with map_drawn set aside) | 0 SBML |
| M7 molecule-step pairs missing | 0 | 0 | 0 |
| Links made small / rows where it acts | 40 / 15 | 349 / 68 | 369 / 68 |
- M2 was 3 before the route-end guard was added (L-alanine line 10, 2-oxoglutarate line 22, succinyl-CoA line 30). M2 counts shared
  molecules of consecutive route steps and the inputs of the first and outputs of the last.
- M7 also checked on the 20 drawn SVGs: 0 missing.
- Not counted by M1: a molecule between two confirmed steps that `route._links` does not call a join (carrier, currency, recycled)
  and that is no longer one big box. Part 1: 11 (H2O, H+, Pi). Part 2: 27 (ACP and acyl-carrier protein 21, L-glutamate 2, myo-inositol 2, tRNA(Glu) 2).
- Solid steps gained 0, lost 0. Known steps unchanged (no step changes).

## Not tested (no cached KEGG map)
- `get/rn00975/kgml` (line 25, g_51), `get/rn00791/kgml` (g_76): the steps needing them have no entry. g_76 is a drawn row.
- g_7 and g_29 have no drawn list at all and no cache miss.

## For the reviewer
- Pictures: `read/01..10` (part 1+2 against slim/loop), `read1/01..10` (part 1 against slim/loop). Key `key.json`, rows `picked.txt` (seed 253, written first).
  Full map only (`pathway.svg`), rendered by `png.py`.
- Sheets of molecules made small: `sheet_read.tsv` (112 links, the read/ rows), `sheet_read1.tsv` (29, the read1/ rows), `sheet_all.tsv` (389, all rows, part 1+2).
- Row names that are numbers are lines of `j247/list.txt`, not pb36 rows.

## Checks to break it
- Rows with no `run["map_drawn"]`: model and SBML the same as part 1 on 81 of 81 (`adversarial.txt`).
- Spellings (case, hyphen, underscore, prime, alpha): `adversarial.txt`.
- Failed lookup and reaction off the map: `tests/unit/test_j253.py` (literal texts).
- `tests/unit` final: 712 passed, 0 survivors. In a bare `git archive` copy one test_lookups test fails on the unchanged base too.

## Cost at run time, not measured live
orient now reads KGML for the maps of every step with KEGG evidence, and the reaction record of a step whose note names no map.
These are extra KEGG requests behind the gate on a cold cache. A run with no KEGG check never reaches orient, and steps added after
orient have no entry.

## Scripts (j253/)
`common.py` rows; `fault.py`, `why.py`; `edit1.py`, `edit2.py`, `edit4.py`, `p2only.py`; `measure.py`, `fill.py`, `compare.py`, `m6.py`, `st.py`, `nf.py`;
`pick.py`, `draw.py`, `png.py`, `svgcheck.py`, `drawn.py`. Outputs `cmp_p1.txt`, `cmp_p2.txt`.

No `slim/ERRORS.md` row: the brief gave no number and does not list the file.
