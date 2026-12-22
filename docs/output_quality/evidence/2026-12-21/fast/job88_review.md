# Job 88 review: APPROVE WITH CONDITIONS (cut down first, then merge)
Diff 38f81e78..bd14869e. t2pw_slim +141 -13, tests +64 -0. Job 89's files untouched. Unit tests 412 passed, 0 survivors. No model call, no hold row, no .env.
Replay reproduced: 8 of 2042 solid steps dashed, 0 gold; go lists 21 off caught, 1 good lost.

## What holds
- run.py's final call works. Four saved rows went through the real run() (lysine, tryptophan, urea, folate; the search loop itself could not replay, its prompt is not cached). Every reaction got a `why`; lysine r4 and tryptophan r4 were dashed and left the SBML. Urea and folate dashed nothing: with the loop missing their step sets differ from the saved ones.
- Coming back works: 1380 remove-and-put-back checks on 56 rows, all equal. No step that was possible for another reason was raised.
- Labels, against KEGG maps, Reactome, UniProt: of the 8 dashed, 7 sit only on other maps; acylcholine hydrolysis has no KEGG reaction to read. NO synthase is on KEGG's Arginine biosynthesis map, which also holds the urea cycle, but not in Reactome's urea cycle. The good line lost (N-acetylglutamate) is truly good: Reactome Urea cycle.
- Two "off" labels are wrong: RHEA:78259 and RHEA:19501 are on the pathway's own map (map00330). True totals: 63 off, 60 good. DHFR and the two QDPR lines are arguable. Read: 35 of the 44 missed lines; 4 of them have no KEGG reaction, 9 were not looked up, and several reactions are on no KEGG map. Rhea's site did not answer.

## Findings
1. HIGH, scope.py:24-41 and 62-70. The KEGG fetch earns nothing. With the go lines put into the file the loop really starts from, the rule catches 23 of 63 and loses 3 of 60 with the fetch, and 23 and 3 without it. On saved rows, no fetch dashes the same 8 plus 8 more, 0 gold; of the 8 more I read 6 as neighbours, 1 real (zymosterol to fecosterol), 1 borderline. The frame already put the pathway's own KEGG steps in the file. Fix: delete record() and judge(), call mark() on the file.
2. HIGH, same lines. With no record nothing is judged: 50 of 106 rows (471 of 2042 solid steps), all 4 plant rows, 86 of 100 plant names. "Citric acid cycle" is missed though KEGG has it as "Citrate cycle". Without the fetch 64 rows are judged. A row with no subject compound should stay unjudged: judging those too cost 12 gold steps of 44 dashed.
3. MEDIUM, agent.py:261. judge() asks KEGG at every merge. If KEGG times out, that is 4 tries of 30 s plus waits each time, against a 1200 s loop. Any error but FetchError ends the loop and its merge. Finding 1's fix removes both. By reading, not run.
4. MEDIUM, scope.py:90 with off_route.py:37. In a real file the 5-use hub limit dashes real steps: ornithine to citrulline (RHEA:19513) and 4-hydroxybenzaldehyde to 4-hydroxybenzoate (RHEA:20305). So 3 of 26 dashed are real (12%), not 1 in 22. Freeing the compounds of cited own-record steps from the limit loses 1, but catches 13, not 23 (20 if H2O2 also joins nothing). Decide after finding 1.
5. MEDIUM, scope.py:95-97. "a paper states it as a step of this pathway" is not known: `core` is the default (schema.py:83) and the loop's prompt has no scope field, so all 15 solid steps with a loop quote are core and never judged. 208 solid steps carry only this reason. Fix the words: "a paper states it; not marked as another pathway".
6. MEDIUM. 110 solid transports get no reason, so "every step" is not met. Fix: a `why` on Transport, or say so.
7. LOW, scope.py:28. The "each too" split adds no reaction on any of the 7 names it touches. Delete.
8. LOW, scope.py:114. "or it has none" is unclear. Split the two reasons.
9. LOW. Carrier proteins and byproducts join steps: heme oxygenase stays under carotenoids through hemoprotein reductase, taurocyamine under arginine through urea.

## Reasons read: 38 kept steps
All true as links except the 6 "a paper states it" (papers not opened). Few help a reader: "it shares myristoyl-CoA with step r8" does not say why r8 belongs. Of 14 "it shares" steps 8 are neighbours: 4 by KEGG map (anthranilate, O-acetylhomoserine, thymidine, phosphocholine), 4 by reading. Of 8 "record" steps, 0. There are 58 "it shares" steps.

## Question 5
| Form | off caught of 63 | good lost of 60 |
|---|---|---|
| job 88 in the real file, with or without the fetch | 23 | 3 (5%) |
| no KEGG id condition for go steps (his labels, 65 and 58) | 36 | 10 (17%) |
| id-only step must chain to a solid step of the file, only when all ids are known (adding job 88 changes nothing) | 30 | 4 (7%) |
| the same link, ids not needed, names as the tools give them | 48 | 16 (27%) |
| the same link, compounds identified by hand | 48 | 6 (10%) |
Names are the limit, not the rule. On 114 saved id-only loop steps the bare link leaves 28 unlinked and I read about 17 of those as real, so code alone must not dash on it.
Next job: the model gives, per step, the file step it joins and the shared compound under the file's name. Code checks that the step is solid, holds that compound, and that it is no currency, GUARD or hub compound. No valid link: possible. Ceiling 48 and 6, at the limit, not under it. Whether the model writes true links needs a live run.

## Conditions before merge
Findings 1, 5, 7, 8 (about 40 lines out of scope.py; mark(), restore(), `scoped` stay). Rerun replay and unit tests. Correct A69: 63/60, 3 lost in a real file.
Note: the no-fetch form was found on these same rows and lists, so no unseen set proves it. I ran his unit.sh, which rewrote j88/unit.json.
Product owner: is it enough that 42 of 106 rows are "not judged" until the model's reason exists?
