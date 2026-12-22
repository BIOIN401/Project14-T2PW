# Job 69 review: APPROVE WITH CONDITIONS (5ab14915 against 70fa8eef)

Measured by me: 55-row replay, only pb3 changes: found 6 -> 9 of 11, extra solid 5 -> 15 (the same when the between check is lost).
Finished live row 3: found 6 -> 10, extra 5 -> 15. Unit tests 360 passed, 0 survivors. Lines: t2pw_slim +46 -10, tests +10 -0.
kegg.py is 377 lines. No names or ids in the code.

## Condition before merge
1. MEDIUM, `lookup/kegg.py:181`. A title that only holds the other name is also taken, all dashed, and the run then skips the between check.
   Replay of saved plant rows: "Propanoic acid biosynthesis" loses its solid M00013 step and goes from 3 to 41 dashed; "Butanoic acid
   biosynthesis" 7 to 41 dashed. Live "Nicotinic acid biosynthesis" now has 51 dashed of 70 steps.
   Fix: keep own maps only. Drop `or f" {_t(t)} " in ...`, the sort at :182 and the second own test at :187. Tried (variant.py): pb3 is the
   same, and plants 18 and 27 go back to their base counts. Plants 39 and 84 were not tried (KEGG refused me).

## Findings that do not block
2. MEDIUM, not this diff: `build/orient.py:153`. Live row 3 draws malate -> fumarate (r24) and fumarate -> malate (r43), both solid. r43 counts as
   support for r24, so the turn is refused. r24 scores as found only because PathBank writes it backwards: read live as 9 right, not 10. Add to ERRORS.md.
3. LOW, `kegg.py:96`. `own_map` matches the end of a title, so a few names own a wrong map. Human: "Phosphoric acid metabolism" gets the pentose
   phosphate pathway (24 solid), "2-Aminopropanoic acid metabolism" beta-alanine (22), "Polysaccharide biosynthesis" N-glycans (32).
   "Phosphate metabolism" already does this on the base. Exact matching would demote the folate map for folic acid. Record as a limit.
4. LOW, `kegg.py:160` and `:241`. Two functions named `find` in one function, and a lazy generator uses the first. Rename one.
5. LOW, `kegg.py:189-193` and `:187`. The two `kegg_own` writes can be one.

## Points asked
- Breadth: I ran all 19,713 KEGG compounds' names through the pick rules. Wrong own maps come from six other names only: phosphate, sulfate,
  alanine, glycan, tRNA, reactive oxygen species. Good gains, 0 solid before: shikimic acid 7, butyric 15, propionic 19, vitamin A 19 (human or E. coli).
  "Pyruvic acid metabolism" also takes all of glycolysis (36 solid), as KEGG's own name would. My named probe stopped at 76 name and organism pairs.
- Row 3 is a better drawing. Before, the cycle broke after 2-oxoglutarate; now it closes. New solid, replay: 4 steps that match 3 gold steps, plus the 2 the between
  check had given. The 10 extras: 1 right (fumarate -> malate, gold is backwards); 4 are parts of 2-oxoglutarate dehydrogenase, with E3 shared; 3 are parts of
  pyruvate dehydrogenase, already drawn as one step; 2 are PEP carboxykinase, real but gluconeogenesis. None is wrong. The enzyme parts are clutter.
- Recursion ends after one level. The use_map leg and `kegg_own` are sound. Between check on row 3: both lost steps come back from the map.
- Worth the lines: yes, after the cut.

KEGG answered HTTP 403 to my probes from about 04:09. Live rows g_18 and g_84 were running then: check their notes for KEGG failures before scoring.
