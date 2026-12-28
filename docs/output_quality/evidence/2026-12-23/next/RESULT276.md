# Job 276 result (coder). Commit 88253728 on slim/fetch-j276, from slim/loop 1ea24d9d

## Cause
out/describe.py _glance, last clause: it asks only llm/second_look.target_ids, which matches the molecule's main name (less L, D, DL).
Row p3_g_50 holds ALA with the synonym 5-aminolevulinic acid, made by R2 and R5, and prints that no molecule has the name.
Rows that print one of the two sentences: 43 by the ranking's count; changed here: 22.

## Change
New out/title.py: matches and rewrites the last clause. describe.py calls it after the word budget (+2 lines, and job 272's
no-map switch removed; 398 of 400). second_look.py: the title-words regex is now a named constant (no change in result).
No other caller of target_ids is touched in behaviour. describe.py itself decides nothing new.

## Marks
- M1: not labelled by the coder. changed.md lists all 22.
- M2: 11 of the 12 names mended. Not farnesene: the file holds (E)-beta-farnesene and no name or synonym "farnesene".
- M3: see/t08 (pool row j224_a_dev24_120): unchanged.
- M4: 22 rows change, one sentence each, the same in description.md and on the page. Nothing else differs (217 rows, check.py).
- M5: pathway.json, SBML, pathway.svg, overview.svg: 0 changed bytes.
- M6: 732 unit tests pass, 0 surviving. describe.py 398, title.py 47.
Old side: slim/loop (git archive in j276/oldtree), pages built from j264/out/old by build.py.

## The 22
13 "a confirmed step makes X, named in its title"; 3 "no confirmed step makes X by that name; one makes Y";
6 "no confirmed step makes what the file calls X". The last six are the ones to read with care: 12, j224_b_dev24_120,
j233-one_fresh24_207, p3_g_16, p3_g_24, sc_s_catecholamine. In 12, j233-one_fresh24_207 and sc_s_catecholamine the entry is a class
name and confirmed steps do make members of it (T3 and T4; two phospholipids; dopamine, norepinephrine, epinephrine).
The words "what the file calls" speak of the file's entry only. If that is not enough, the smallest change is to keep the old sentence
when nothing is made (drop two lines in out/title.py); the old sentence is then untrue on those six.

## Dead ends
- The new clause inside _glance changed its length, so the word budget grouped the LPS route differently (M4). Moved after the budget.
- A first wording, "no confirmed step makes catecholamines", was false as biology. Replaced before this commit.

## Limits
- "A and B" is split only when the whole title matches nothing. Comma lists are not split.
- A reversible step counts its inputs as made, as before (rows 26 and rn2_s_pantothenate: CoA by R1, both ways).

## Repair round (verdict j276rev). This replaces the 22 above
Commit b26df2d9: the "what the file calls" clause and its test line are gone (reviewer's fix A); where no step makes the molecule the old
sentence stays. title.py imports STRIP from inputs/target.py; llm/second_look.py is as on slim/loop. Job 272's no-map wording is back
(removing it saved nothing). Against 1ea24d9d: 16 rows change, one sentence each, 0 other changes, 0 changed bytes in json, SBML, pictures.
M2 stays 11 of 12. changed.md lists the 16. changed_fix1.md is the same list.
Commit b4b94bab, words only: describe.py (two strings) and route.py (the run note). Against b26df2d9: 21 and 7 rows,
nothing else (check4.py). Saved pathway.json of 7 old rows keeps the old run note; only new runs write the new one.
Not changed: out/overview.py says it only in a docstring (line 52). vendor/diagram/render.py:2205 labels a band of the map
"longest chain": the renderer's own chain, a different computation, not read further.
Unit tests 732 passed, 0 surviving, on each commit. Lines against 1ea24d9d: see the report. git merge-tree with slim/loop: clean.
