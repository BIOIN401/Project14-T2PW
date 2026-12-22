# Job 70 review: REQUEST CHANGES (167dc760 against 1a23b689). Keep fix 1 after a cut, drop fix 2.
Replay repeats exactly: found 654 to 654, extra 558 to 543, solid 1294 to 1260. Unit tests 363 passed, 0 survivors. No new solid steps.
Live order (I undid what Rhea and UniProt write later; approximate): extra 557 to 544, found the same.
Lines: t2pw_slim +90 -3, tests +52 -0. rejoin.py is 253 lines. No single-compound names or row ids in the code.
## Must change
1. HIGH, `build/rejoin.py:86`. Any shared synonym joins two compounds. Saved plant run 11 joins "ACP" into "malonyl-acyl carrier protein (ACP)"
   (only a dashed step is hit there). My pairs also join: L-alanine "Ala" with 5-aminolevulinic acid "ALA", the two "DHA", 1,2- and 1,3-diacylglycerol.
   Fix: the shared name must be the display name of one of the two. Plant 11 is then clean, extras the same.
   "ALA" as a display name still joins alanine; `guarded` in lookup/compounds.py stops that for 1 more extra.
2. HIGH, `build/rejoin.py:94`. `any(_same)` bridges: D-alanine (KEGG id), alanine (flat key) and L-alanine (no KEGG id) become one.
   Fix: at most one stated stereo block per group, beside the KEGG test at :95. No extra lost.
3. HIGH, `build/rejoin.py:215`. Fix 2 always writes reversible. pb14 r27, a bile acyl-CoA thioesterase, goes to the SBML as reversible because the
   search loop copied it backwards. A paper's `reversible=False` is overwritten too (my pair). Without the line, pb3 keeps only the wrong arrow.
4. MEDIUM, `build/rejoin.py:197`. A step with no EC takes the other's enzyme: creatine to creatinine (no enzyme) gains creatininase, EC 3.5.2.10.
5. MEDIUM, `build/rejoin.py:109`. "5 aminolevulinic acid" or "2 oxoglutarate" typed with a space gets coefficient 5 or 2 (my pairs).
   The coefficient rule removes no extra in live order, 1 on finished files. Delete it.
## Should change
6. MEDIUM, `build/rejoin.py:105-107`. 26 of 72 joins drop a ChEBI id, and pb12 and pb13 pair one form's formula with the other's charge.
   Keep the id in `suggestions` as `remerge_same_ids` does, and take formula, charge, key and SMILES together.
7. MEDIUM, RESULT.md. The glutathione and ketone backwards joins do not happen live: Rhea fills those steps later (`run.py:333`, `:346`).
8. LOW, `build/rejoin.py:191`. A search-loop guess (common_sense) counts as "the paper" and beats KEGG's direction (pb2 r59, dashed).
## Points asked
- All 72 compound pairs on the 55 rows are right. The faults come from 179 other saved runs and my own pairs.
- Backwards, 6 solid. Dropped arrow: pb3 right; pb4 real; pb6, pb14, glutathione wrong; ketone real (the paper's r9 still draws it).
- A second run changes nothing on any of these runs. On the 55 rows: no dangling reference, no compound newly on both sides of a step.
- Worth, live. Fix 1: 9 extras, 26 solid copies, 63 lines (KEGG id 0 extras, structure 5, names 4). Fix 2: 4 extras, 4 solid, 27 lines.
- With 1, 2 and 5 done and fix 2 dropped: extra 557 to 548 live, found the same.
- Reuse for backwards copies (not tested): `llm/agent_ground.py:152 copy_of_solid` refuses a loop step that cites a solid step's accession, but
  `agent.py:252` asks it only for "k4" steps. pb4 and pb14 cite the same KEGG id as the step they copy.
- I printed `hold10.txt` (row numbers and names). No hold run was opened.
