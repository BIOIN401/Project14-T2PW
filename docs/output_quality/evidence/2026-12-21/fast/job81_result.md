# Job 81: right steps scored as missed. Is our naming at fault?

Branch `slim/fetch-j81`, worktree `C:/t/slimfetch/wt81`, head fc831d27. No live runs, no model calls. Hold rows and .env not opened.
- 9d2b1a4c and 7559ff4c: loop compounds take KEGG ids; a one-letter key is no PathBank name. 2b486569: merge of slim/build-kdfkfd (dfbec760).
- aea02d15: review conditions 1 and 2. 88dd212d: condition 3, reverted by fc831d27.
- Lines against slim/build-kdfkfd: `t2pw_slim/` +53 -7, `tests/` +34 -2. Unit tests 391 passed, 0 survivors. No file over 400 lines.
- The causes were outside the files the brief named (llm/agent*.py, lookup/pathbank_local.py). The merge had no conflict.

## The 23 S steps by fault
| fault | steps | n |
|---|---|---|
| ours too general though the run's papers name the exact one (polyprenyl, the run says Q6 and hexaprenyl) | 222: 0 1 2 3 6 7 | 6 |
| missing id (fixed) | 120: 9 26 | 2 |
| wrong id: the paper's "diacylglycerol" got one species (CHEBI:88364), beside KEGG's own 1,2-diacylglycerol record | 111: 9 12 | 2 |
| carriers missing: the solid step is bare (N2 to NH3; deamido-NAD to NAD+ with no ATP or glutamine) | 214: 0, 124: 3 | 2 |
| gold names another KEGG compound (C00679 in R02752 is ours, C03921 in R08056); ours is a real step | 118: 9 | 1 |
| ours is right, only the scorer cannot see it | 217 (two PathBank rows for HSe-), 219 x2 (ring form), 119 (coenzyme B12), 111.14 (C00641 against generic C00165), 120: 0 8 20 (charge or stereo form), 222: 4 5 (KEGG writes the quinol; these two also carry the generic polyprenyl name) | 10 |

## Cause found and fixed
`llm/agent_tools.py` kegg tool read only the DEFINITION names of a KEGG reaction, never the EQUATION ids. So a loop compound had no KEGG id although the page read named it.
`lookup/pathbank_local.py:104`: the key of "e-" is "e", PathBank's one-letter code for glutamate. An electron got glutamate's PathBank id (3 compounds), so the scorer could read it as glutamate.

## Replay, base (j77, d28f029f) against 9d2b1a4c (all 98 non-hold rows with a pathway.json)
| set | solid found | solid extra | dashed found | dashed extra |
|---|---|---|---|---|
| dev24 | 117 to 119 | 257 to 255 | 31 | 344 to 345 |
| fresh24 | 83 to 84 | 197 to 196 | 53 | 226 to 228 |
| pb36 | 448 | 333 | 157 | 505 to 506 |
| set32 | 215 | 235 | 60 | 430 |
| all | 863 to 866 | 1022 to 1019 | 301 | 1505 to 1509 |

The merged head was not replayed on all rows.

- No solid step added, removed or demoted. No model-cache miss differs from base. fresh24 224 has no pathway.json and is left out.
- Newly found, read by hand, all right: dev120 9 (second Kdo), dev120 26 (lauroyl transfer), fresh207 25 (CDP-choline plus diacylglycerol to phosphatidylcholine).
- 4 new dashed steps, all KEGG reactions cited in their evidence, real but not in PathBank: dev105 (R01013), fresh207 (R02053, R01309), pb36 row 4 (R01054, ADP-ribose).
- Ids: 47 compounds gained a KEGG id they did not have. 2 changed, both to the right one: "Alcohol" was ethanol (C00469), now the class C00069. "Ubiquinone" was Q10 (C11378), now C00399.
- The one-letter commit came after the replay. Removing those 3 ids from the replayed files changes no row's score.

## Review conditions
1. `pathbank_local.py`: a short guarded symbol decides only when a longer name of the compound fits the same row (or the row holds that L-/D- form); a stated L-/D-/(R)/(S) refuses a row with only the opposite form. NFKC before `guarded`, so N2 and NH3 keep ids. The one-letter line stays ("e-" is not guarded).
   On the saved rows 26 by-name ids change and no score moves (solid found 866, extra 1019 before and after). Lost though right: Kdn. I did not check THP, TSH or homophenylalanine by hand.
2. A KEGG name read with two C numbers sets no id (9 such names in the cache; one saved row had a loop id on one, its id is unchanged).
3. Tried and left out. Rows dev102, s_aba, s_ketone, s_thiamine (and dev117) replayed with and without it on the merged head. It changes one thing: in s_aba the solid KEGG step ABA glucose ester hydrolysis (R09723, organism gene, its own enzyme) goes dashed.
   The new id makes it the mirror of the paper's "ABA + glucose to ABA-GE", which is the glucosyltransferase reaction with UDP-glucose written with free glucose. A real step would be hidden behind a doubtful one.
- The other differences on those rows between the old base and the new runs come from the merged jobs, not from job 81 (same result without my review commits).
- Job 78's mirrored-step join applied to every saved base and replayed row: the loop ids of 9d2b1a4c make it dash nothing more (0 rows differ).

## Wider look (replayed rows, before the review conditions)
- Class name, one species as id: 5 records in 3 rows (diacylglycerol, triacylglycerol).
- Exact source, class or no id: the polyprenyl chain (row 222); "N₂" and "NH₃" get no ChEBI id (subscripts, 2 compounds).
- One PathBank id on two compounds with different ChEBI ids: 44 cases in 33 rows. d-aspartate is fixed by condition 1. Still wrong, from PathBank's own name list: inosine with indole-3-carboxaldehyde, thiosulfate with tetrathionate; also adenosylcobalamin 5'-phosphate.

## Not built
Chain length for row 222. Renaming "polyprenyl" to "hexaprenyl" in the saved file finds 0, 1, 2, 3, 6, 7: found 0 to 6, extra 15 to 9. That is an upper bound by names only.
Real code needs a chain table (Qn and hexa to deca), a rule that the run's papers name exactly one length, and new ids for every renamed compound, or the name is exact and the id stays a class.
One saved row would gain (only other polyprenyl row, pb36 4, is not a quinone). It is a rule for one compound family, so I leave it to you.

## Patches for `lookup/compounds.py` (not made)
1. Lines 144 to 173: more than `chebi_pick.MAX_HITS` distinct molecules means the name is a class. Set `is_class`, keep the hits as suggestions, set no id. Cause: `_choose` gives up over 8 hits (line 208) and the first structured hit of a 50 row search is taken (`sources.py:129`).
   This changes the standing PO rule "else the first hit". Needs a ruling. It removes wrong species ids. It finds no gold step by itself (PathBank wants KEGG C00165 there).
2. Line 124: look up `unicodedata.normalize("NFKC", name)`, so "N₂" and "NH₃" get ids. 2 compounds, no gold step measured.
3. Line 107 keeps only 10 ChEBI synonyms. I did not check whether "coenzyme B12" is cut there. No change proposed.

## Scorer changes to consider (NOT made, S3 and S5 untouched)
| change | gold steps gained (replayed rows) |
|---|---|
| count the charge and tautomer ids the run already holds in `run.chebi_families` | 10: dev 106 107 120, pb36 1 5 14 23(3), set32 folate |
| read furanose and pyranose names as the plain sugar | 3: fresh215 1, fresh219 2 |
| myristoyl/lauroyl/[acp] name aliases | 0 |
These were simulated by measuring scripts. The new matches were not each read by hand.

## Open for the product owner
- Class-name rule: a name matching more than 8 different ChEBI molecules gets no id (patch 1). Changes "else the first hit". It must also skip PubChem. Finds no gold step.

## ERRORS row (text for A62)
| A62 | Right steps scored as missed | Job 81, 23 steps: at most 10 are scorer only; 6 polyprenyl names where the chain is known, 2 missing KEGG ids, 2 a species id on a class name, 2 bare steps without carriers (214, dev124 step 3), 1 another KEGG compound in the gold (dev118 step 9) | the loop read KEGG names and not ids (`agent_tools.py`); short symbols and "e-" took other PathBank rows; over 8 ChEBI hits still picks one (`compounds.py`) | ids fixed: solid found 863 to 866, extra 1022 to 1019. Open for the product owner: the class-name rule (no id over 8 molecules). Chain length not built |

## Scripts (all in `C:/t/slimfetch/j81/`)
`run.sh` wrapper, `chain.sh` with `full.py`, `common.py` (replay, output `C:/t/j81/full/kid/`), `cmp.py` (table), `idcmp.py` (ids), `sim.py` (scorer and chain numbers, shared ids), `pb3.py` and `pb4.py` (PathBank names), `eminus.py`, `dump.py`, `recs.py`, `one.py` (the 23 steps), `dash.py`, `g207.py`. Review round: `full2.py`, `chain2.sh`, `chain3.sh` (outputs `full/fix`, `full/merged`), `idnew.py`, `cmpfix.py`, `cmpmg.py`, `aba.py`, `r11.py`, `kids.py`, `mirror.py`. An early version of `cmp.py` mislabelled which equation was matched (it numbered dashed steps too). The table and changes above come from the corrected script.
