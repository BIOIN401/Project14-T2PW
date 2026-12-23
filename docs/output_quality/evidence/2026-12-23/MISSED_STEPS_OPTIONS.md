# Recovering the 191 map steps: options measured

Base: `slim/loop` at 561b400f. No model calls, no pipeline code changed. KEGG and UniProt answered live. ChEBI, Rhea, Reactome and PathBank were not reachable.

## How it was measured

- **Target:** the 191 MAP steps in `2026-12-21/fast/job75_causes.csv` (48 new names). 161 are on a KEGG map with a gene of the organism, 9 on a map without one, 1 on no map, 20 have no KEGG reaction (16 of those in row 122). The code now on `slim/loop` already draws 6 solid (row 124). So about 155 can still be reached through KEGG.
- **Recovered** means the reaction was matched to the missed step by name and then read by hand. Ten false matches were removed.
- **Off pathway** on the 48 names is one reader's judgement. The full PathBank lists for those names are not in the repo, only the missed steps.
- **Second check:** 32 names whose full PathBank list is in `slim/tests/gold`.

## Results

| Rank | Option | Of the 191 | Other missed steps | New steps read as on pathway, not on the missed list | Off pathway | 32 names: found / not matched |
|---|---|---|---|---|---|---|
| 1 | A. UniProt pathway label, linked steps only | 28 | 7 | 45 | 29 | 5 / 16 (by hand at least 6 / 7) |
| 2 | B. KEGG module whose title is in the name | 16 | 2 | 6 | 0 | 0 / 0 (never fires) |
| 3 | T. tRNA step for an amino acid name | 4 | 0 | 2 | 0 | 2 / 0 |
| 4 | C. Gene-backed reaction between two compounds already drawn | 0 | 6 | not read | up to 16 | 1 / 6 |
| 5 | N. Neighbour modules, common compounds excluded | 9 | 2 | not read | up to 141 | 1 / 102 |
| - | Yardstick: every map of the subject compound | 48 | 33 | not read | up to 3165 | 47 / 2741 |

C, N and the yardstick are raw name matches, not hand read. A, B and T do not overlap: together they recover 48 of the 191 for 29 off-pathway steps.

Variants of A: without the link rule 28 recovered, 44 off. Only labels whose own subject is the name, linked: 17 recovered, 15 off. N with common compounds: 12 recovered, up to 569 off.

## A. UniProt pathway label

Reviewed UniProt entries carry a curated pathway line, for example "Amino-sugar metabolism; N-acetylneuraminate degradation; ... step 4/5". Slim does not read it. Take the organism's enzymes whose line names the run's subject and agrees on making or breaking. Take one Rhea reaction per enzyme. Keep it only if it shares a main compound with another step.

Recovered, by row and PathBank step number:

| Row | Steps and reactions |
|---|---|
| 207 Phospholipid Biosynthesis (11) | 0 and 23 RHEA:19709; 1 RHEA:16229; 7 RHEA:15801; 10 RHEA:27429; 16 RHEA:27606; 17 RHEA:20828; 18 RHEA:12593; 19 RHEA:33751; 22 RHEA:15325; 27 RHEA:12837 |
| 120 Lipopolysaccharide Biosynthesis III (4) | 4 RHEA:23104; 5 RHEA:14053; 6 RHEA:11500; 7 RHEA:23448 |
| 218 N-Acetylneuraminate... Degradation (3) | 2 RHEA:23932; 3 RHEA:22936; 5 RHEA:12172 |
| 107 Arginine and Proline (2) | 0 RHEA:10932; 2 RHEA:24020 |
| 216 Anhydro-MurNAc Recycling (2) | 2 RHEA:24952; 3 RHEA:26410 |
| 219 Fucose and Rhamnose Degradation (2) | 8 RHEA:25580; 9 RHEA:14277 |
| 108, 115, 118, 220 (1 each) | 4 RHEA:23916; 6 RHEA:20249; 3 RHEA:18841; 6 RHEA:10152 |

Off pathway (29): row 120 7, row 207 6, row 214 6, row 117 4, row 111 2, rows 107, 108, 124, 220 1 each. Examples: L-Ara4N lipid A changes in 120 (RHEA:24702, 24710, 27722, 27734); allantoin steps under "Nitrogen Metabolism" (RHEA:17029, 27485, 15329, 22984, 11304); glutathione steps under "Sulfur Metabolism" (RHEA:13557, 13285, 21272). Every step and verdict: `option_a_steps.csv`.

Limits:
- Row 207 gives 11 of the 28. Ten of those are written for a lipid class ("a 1,2-diacyl-sn-glycerol") while PathBank names one species. The scorer may not credit them until the class-name question in row A62 is settled.
- The rules were adjusted while looking at these 80 names, so expect a somewhat worse result on fresh ones.
- On the 32 full lists, 16 steps matched no gold step by name. By hand, 7 are truly not in the list: RHEA:25800, 14005, 10112, 21980, 70587, 45948, 32443. The other 9 are gold or already drawn steps under another name.

## B. Module title inside the name

M00087 "beta-Oxidation" is read when every word of the title is in the name, and cut to the chain length the name gives.

- Row 101 (medium chain), 11 of 11: R04170, R04741, R04742, R04754, R04744, R04743, R03778, R03777, R04746, R04745, R04747.
- Row 104 (short chain), 5 of 6: R04751, R04749, R04748, R01177, R03026.
- Also R03857 and R01975, now only dashed.
- Not on the missed list: R04751, R04749, R04748, R01177 in row 101 (the C6 round), R01175 and R00238 in row 104. All are real beta-oxidation steps, but the C6 round is outside PathBank's medium-chain list.

It helps two of the 80 names, so this is thin evidence of a general gain. Without the chain-length cut it adds 66 steps in place of 6.

## T. tRNA steps

- Recovered: 203 R05577 (Asp), 205 R05578 (Glu), 107 R03646 (Arg) and R03661 (Pro).
- On the 32 names: R03655 (His) and R03650 (Cys), both in the gold.
- Unmatched: R03038 (Ala, row 115) and R03660 (Phe, row 121).
- PathBank writes 2-oxoglutarate, not glutamate, as the substrate of the step in 205, so that one may not score.

These steps are protein synthesis. PathBank counts them; whether we should is a product owner ruling.

## C and N

- **C:** recovers none of the 191.
- **N:** modules that start where the route ends or end where it starts. Same failure as A53.

## Not measured

- **Full runs.** Paper reading and model names need OpenRouter. Overlap between these options and paper steps is unknown.
- **Exact extras on the 48 names.** Their full PathBank lists are not in the repo.
- **C on top of paper steps.** Only tested on steps KEGG gives.
- **Rows 116 and 213.** Their fixes (jobs 71 and 79) need model names, so some of their 15 steps may already be recovered.
- **Reactome.** Host blocked.
- **Any model-based choice.** Not allowed here.

## What stays unreached

137 of the 191 after A, B and T and the 6 already drawn. Largest: row 122 (18, mostly no KEGG reaction), 207 (12), 113 (11), 213 (8), 116 (7), 205 (7), 223 (6).

## Next

Build A with the link rule. Drop N. B is a small safe follow-up.

A fair test before merging: names not used here with full PathBank lists. Pass if it finds at least as many gold steps as it adds steps outside the list.

`scripts/` holds the experiment code as a record. Its paths point to a session scratch folder, and the KEGG and UniProt replies are not included.
