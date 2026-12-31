# Job 417 RESULT: why compounds sit only in dashed steps, and what a species-listing rule would reach
Count only. No tree changed, no commit, no model call, no network, KEGG cached answers only (read through `Cache.part`, nothing written).
Rests on 2 runs (gemma@o1, gemma@o2, code 123287ad), the same 30 rows as job 416 (row 401 has no pathway data; 29 rows count). Every figure is given per run.
Scripts (in this folder, run with run1.sh j417 C:/t/frz-e3dc): classify.py -> cls.json (reason per step), group.py -> group.out, part2.py -> part2.json (+ `wide` variant), part2b.py, part3.py, part3b.py, joincls.py, agrp.py, rs.py, probe.py, explore.py.
Same base as job 416: 435 dashed-only compounds per run, 39 and 37 pieces, 10 and 8 extra pieces (reproduced).

## Part 1. Why each dashed step stayed dashed
Counted steps: shown, not solid (status possible, or scope neighbour), holding at least one non-side compound that is in no solid step. o1: 379 steps, 435 compounds. o2: 368 steps, 435 compounds.

How the package decides (read in `build/scope.py`, `lookup/kegg_solid.py`, `lookup/kegg.py:311`, RULES.md 5):
1. A step is solid when status is not possible and scope is not neighbour. A paper step is solid unless it is marked unclear, a neighbour, or it fails a later rule.
2. `dash_unconfirmed` (PO 2026-12-23): a solid step with no database record and no Rhea match becomes possible.
3. `scope.mark`: a step with no chain of main compounds to the pathway subject or to a step that belongs is dashed; so is one the model called a neighbour with no tie (`off_route`).
4. A KEGG map step is solid only when the map is the pathway's own title (`own_map`) or the frame's module, AND the organism has a gene for the reaction by EC (or by KO ortholog). No gene, no EC or KO, another map, or a step written the other way round of another: possible.
5. A step whose quote is about another organism, or that the search loop proposed with no tool result, is possible.

Reason of each step (first that applies, read from the step's own fields, notes and evidence). Columns: steps, compounds reached, compounds reached only through this group, rows. o1 | o2.
| reason | o1 | o2 |
|---|---|---|
| A paper states it, no database record, no Rhea match (dash_unconfirmed) | 111 / 123 / 102 / 20 | 98 / 115 / 98 / 17 |
| B scope rule: no link, or marked as another pathway's | 8 / 12 / 12 / 5 | 17 / 24 / 17 / 4 |
| C a record exists, the organism has no gene: full EC | 104 / 161 / 113 / 10 | 104 / 162 / 113 / 11 |
| C same, incomplete EC (x.y.z.-) | 6 / 11 / 8 / 3 | 5 / 10 / 7 / 2 |
| C same, no EC | 5 / 9 / 6 / 5 | 8 / 15 / 9 / 3 |
| D map record with no EC or KO, no gene can be checked | 17 / 32 / 16 / 6 | 17 / 33 / 16 / 6 |
| E KEGG map record is another pathway's (bigger) map | 43 / 66 / 37 / 3 | 42 / 65 / 37 / 3 |
| F faded: neighbour, solid status | 3 / 2 / 2 / 1 | 1 / 1 / 0 / 1 |
| G own map, no EC, no gene text, still possible | 2 / 4 / 2 / 1 | 2 / 4 / 2 / 1 |
| H1 demoted: model called it a neighbour, nothing ties it | 19 / 30 / 24 / 8 | 14 / 25 / 22 / 6 |
| H2 demoted: quote is about another organism | 22 / 25 / 14 / 6 | 11 / 14 / 5 / 4 |
| I neighbour, no link, status possible | 3 / 2 / 2 / 1 | 0 |
| J paper step, possible, no record, no demoting note | 7 / 8 / 3 / 4 | 11 / 13 / 7 / 5 |
| K1 search loop proposed it, no tool result backs it | 6 / 8 / 3 / 4 | 6 / 11 / 4 / 5 |
| K2 KEGG connect, a join of two compounds, organism gene listed | 14 / 18 / 0 / 8 | 20 / 27 / 0 / 8 |
| K2b same, no gene | 1 / 1 / 0 / 1 | 1 / 1 / 0 / 1 |
| K3 "one of several reactions KEGG lists for a pair" | 3 / 5 / 1 / 1 | 3 / 5 / 1 / 1 |
| K other | 5 / 10 / 7 / 5 | 8 / 13 / 5 / 4 |
| total | 379 / 435 | 368 / 435 |
Reading: the two largest are "no record in any species" (A, about 28% of the compounds) and "the organism has no gene for the EC" (C, about 40%). Cache check of C with a full EC: the saved KEGG answer holds no gene of the organism in 100 steps per run; the exceptions are one Rhea step in 403 (o1, held under a different EC, a gene is in the cache), one with no organism code (both runs) and one not cached (o2). So C is a true absence, not a lookup miss. Many C and E steps are other pathways' steps from a bigger map (row 509: map00999 covers six pathways).
Limit: reasons are read from notes; the K group is only as good as the note patterns, 5 and 8 steps are unplaced ("K other").

## Part 2. What a species-listing rule would reach
Rule S: a dashed step becomes solid when a curated database lists that reaction as part of this pathway for this species.
Sources in the saved data (found by reading the cache and the 58 pathway.json files):
- Present: KEGG reference map and module reaction lists (`link/rn/mapNNNNN`, module records), and the organism's gene per EC (`link/<code>/ec:`) and per KO (`link/ko/rn:`, `link/<code>/ko:`). KEGG's organism map lists a reaction exactly when the organism has a gene for its KO, so S for KEGG is "own map or module citation + organism gene". This is what `make_solid` already does by EC.
- Reactome human events are cited by 403 only: 2 dashed steps per run, both are written the other way round of a solid step (repeats), so S leaves them.
- Absent: no PlantCyc, PathBank, MetaCyc step cites a dashed step in any of the 58 files; no organism-map reaction list (`hsaNNNNN`/`athNNNNN` KGML) exists for any row's pathway (10 `ath` KGML files are cached for other maps, none of these rows' pathways).
- Any-species (reference) listing, counted apart: the step cites its own map or module but the organism has no gene by EC or KO: 37 steps per run among the counted ones (o1 and o2). These are not reached by S.

S as run (own map or module citation, organism gene by EC from the note, else by the cached reaction -> KO -> organism gene route; a step written the other way round is left):
| | o1 | o2 |
|---|---|---|
| dashed steps counted in part 1 | 379 | 368 |
| made solid by S, steps in the counted set | 2 (0.5%) | 2 (0.5%) |
| made solid by S, all dashed steps (also those whose compounds are in solid steps) | 5 | 5 |
| by EC gene in the note | 0 | 0 |
| by KO route (cache) | 5 | 5 |
| compounds that leave "only dashed" | 4 | 4 |
| extra pieces joined (of 10 / of 8) | 2 | 2 |
| job-416 joining steps reached (distinct joining steps 19 / 14) | 2 (501 R07887, 515 R10480) | 2 (501 R07887, 515 R10480) |
| pieces before -> after | 39 -> 38 | 37 -> 36 |
Per 18 extra pieces (both runs): 4 joined (501 and 515, each run). The 518 steps add 1 piece each run (r14 and r15 touch no solid step) and join none of its 3 pieces.
The five steps (both runs, same steps), each labelled from its record: 501 R07887 OPC8:0-CoA ligase step (KEGG module M00113, K10526, ath genes in the cache): right. 515 R10478 and R10480 (KEGG map00254, own map, afv genes by KO in the cache): right. 518 R11671 and R11673 (KEGG map00333, own map, genes by KO in the cache): right. I read KEGG records only; no paper was read.
A false pass was found and removed while building the test: 501 o2 r15 (R07902) passed through another reaction (R07899) cited on the same step, so the KO route must use the own-map or module citation only. R07902 itself has no KO.
Variant `wide` (not the rule): a bigger map whose title names the pathway among others, with an organism gene: 17 steps per run, all in row 509 (map00999). It makes 17 more steps solid, splits 1 piece into 9 (509), joins 0 more pieces. map00999 holds six pathways; the package's own table says a bigger map's steps are right about one in six. Not recommended.

Marks (fixed in the brief): build if at least 20% of the counted dashed steps or at least 10 of the 18 joining steps. Result: 0.5% and 2 of 19 (o1), 2 of 14 (o2); by pieces 4 of 18. Under 10% and under 6: **NO**. The job in part 3 goes next. The five steps S does reach are right by the record (see above), so a KO fallback for the gene check is a small gain the main session may take on its own: 5 steps, 4 compounds, 2 pieces per run.

## Part 3. A reason that covers more than the rule
The rule reaches 2 steps and 4 compounds per run; every reason in part 1 covers more. Largest: (1) C, the organism has no gene (161 compounds, 10 to 11 rows), which is a true absence by the cache, so nothing to fix. (2) A, paper states it and no database lists it in any species: 111 and 98 steps, 123 and 115 compounds, 20 and 17 rows. Within A (o1 | o2): Rhea asked and no record fits 72 | 71 (of which 50 | 49 have a main compound with no ChEBI or KEGG id); Rhea not asked because no enzyme id, EC or ChEBI on both sides 38 | 26 (35 | 25 with a main compound with no id); other 1 | 1.
Five examples (o1, step, compounds, note): 501 r1 (membrane lipids, alpha-linolenic acid; "Rhea was not asked: the step has no enzyme id, EC number, or ChEBI ids on both sides"); 501 r4 ((13S)-hydroperoxylinolenic acid, Z-3-hexenal, 12-oxo-cis-9-dodecenoic acid; same note); 502 r3 (p-coumaryl alcohol, p-coumaryl-CoA, p-coumaryl p-coumarate; same note); 502 r6 (coniferyl alcohol, feruloyl-CoA, coniferyl ferulate; same); 502 r7 (sinapyl alcohol, feruloyl-CoA, sinapyl ferulate; same).
Other reason tried and ruled out: "the EC check cannot decide" (no EC or incomplete EC): 28 steps o1, 30 o2; by the cached KO route 1 step finds a gene in o1 and none in o2 (501 R07887, already counted above); 14 per run have a KO with no organism gene, 8 per run have no KO, 5 (o1) and 8 (o2) have no KEGG id or organism code. No job.
Proposed job (3 lines): "Name-only lookup for paper-only steps". Take the A steps whose main compounds lack a ChEBI or KEGG id (85 | 74 steps, 77% | 76% of A). Count, on saved runs and cached answers, how many have a compound that a name lookup (ChEBI or KEGG by synonym) resolves, and for those how many then get a Rhea or KEGG reaction with the same two sides. Settle as no if fewer than 10 steps per run gain a record.

## Beyond the brief (read, not judged)
The joining steps by reason (o1 | o2, 19 | 14 distinct steps, from joincls.out): C organism has no gene 8 | 8 (rows 501, 518, 412); A paper only 4 | 3; H1 neighbour demotion 2 | 0; F faded 1 | 0; G 1 | 1; K, K1, K2 3 | 1; B 0 | 1. So C and A hold 12 of 19 and 11 of 14: the pieces are held by steps with no record or no gene, which S cannot raise.

## Not checked
- Cache holds no organism-map reaction list for these rows, so S was built from reference record + organism gene; KEGG's own organism map was not read.
- Only KEGG evidence of the five steps was read; no paper, no UniProt.
- Part 1 reasons come from note patterns; 13 and 15 steps are "K other" or J (no demoting note found).
- Rows 401 to 412 (no key) have 2 of the 18 pieces (412); counted as the other rows.
- Usage: weekly 83% at start, no reading taken since.
