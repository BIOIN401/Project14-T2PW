# Plant batch: why rows failed or came out thin

2026-12-21. Batch: 100 plant rows (81 Arabidopsis thaliana, 19 another plant) run by name on code `ece762e8`, in `C:/t/vis-runs/slim-1to100`.
All code paths are under `slim/t2pw_slim/`. I changed no code and ran no pipeline. KEGG lookups were read-only and cached. My scripts and outputs are in `C:/t/slimfetch/plantfail/a/`.
"Estimate" marks a number I could not measure exactly.

## 1. Summary

Counts, by where the row first died:

| Stage | Rows | Count |
|---|---|---|
| Paper search, zero candidates | 19 30 33 34 35 49 52 59 68 79 94 97 99 | 13 |
| Paper search, candidates but none state steps | 45 (29 found), 55 (7), 64 (6), 73 (7), 83 (1) | 5 |
| Paper search, only wrong-organism papers | 37 (Medicago), 38 (Arabidopsis, row is tomato) | 2 |
| All 20 failed rows | the frame (KEGG, Reactome, PlantCyc by name) found no usable route in all 20 | 20 |

So every one of the 20 failed rows died at the same first place: the paper search kept 0 papers and the name-only frame gave nothing solid. The last stop text is the same for all 20 ("The model found no pathway steps in the paper text"). It is misleading, because for these rows there were no papers at all (`run.py:211-221`).

Second death: 10 of the 20 (19 30 35 38 55 59 73 79 83 99) did get dashed `possible` steps from the search loop, and then the run stopped anyway at `run.py:246-248` (a run with only possible steps and no paper stops). Job 49 part a removes this stop. The other 10 (33 34 37 45 49 52 64 68 94 97) proposed nothing.

Fair failures against pipeline gaps (my judgement, from KEGG compound, map and gene lookups for the row's own organism):

| Verdict | Failed rows | Thin rows |
|---|---|---|
| Fair (no plant route, or wrong organism in the batch) | 45 55 64 73 79 52 (and 37 49, unsure) | 46 100 |
| Pipeline gap | 19 30 33 34 35 38 59 68 94 97 99 | 13 14 26 98 72 |
| Unsure | 83 | 65 48 |
| Short or small by nature | none | 32 44 56 61 63 78 93 |

Counts: failed rows 20 = 6 fair + 2 probably fair + 11 gap + 1 unsure. Thin rows 16 (15 plus row 46) = 2 fair + 5 gap + 7 short by nature + 2 unsure.

Note on organism: rows 55 (linamarin) and 79 (lotaustralin) are made by other plants (cassava, Lotus), not by Arabidopsis, so they fail fairly only because Arabidopsis was the organism. Rows 45 (lactose), 64 (creatine) and 73 (itaconate) have no known plant route, so another plant would not help.

Passing rows: I checked 15 (2 3 6 8 9 10 24 39 58 67 80 85 88 90 96). In every one the main route to the target is present as solid steps, except rows 24, 39, 67 and 90 (see section 3). Every checked row also carries solid steps that belong to another pathway.

Drawing check result: all 80 drawings match `pathway.json` and the SBML on steps, compounds, enzymes and arrow direction. Two faults matter: 13 drawings leave out dashed steps and the SVG does not say so, and 6 draw a possible transport solid (section 4).

Root causes that repeat across rows (details in the table):

1. The paper search uses the exact phrase `"<name> biosynthesis"` plus the organism. That gives 0 Europe PMC hits in almost every failed row. The bare target name gives hits for 9 of the 14 rows that skip it (19 34 35 38 49 59 68 79 94).
2. OpenAlex answers 429 in 95 of 100 rows. Each call is retried 3 times with waits up to 60 s, so about 180 s per call and about 360 s for rows with two queries. Only rows 1 to 5 got through. This slows runs and gives no papers.
3. Names are shortened PathBank names with no locants (Methylbutanal, Hexenal, Butanedione, Oxopropanal, Methylenebutanedioic acid, Oxo-2-pyrrolidinecarboxylic acid). The name alone blocks KEGG, ChEBI and Europe PMC for about 14 rows.
4. The KEGG frame finds a map only by the target's name, never by the target compound's own maps.
5. The search loop proposes steps, but the grounding gate keeps most of them `possible` (table in section 2).
6. Unpaywall is off in 54 rows (no `UNPAYWALL_EMAIL`) and CORE is off in 70 rows. Seven thin rows have only abstracts (13 26 32 44 48 65 93).

## 2. The 36 rows

Columns: status (F failed, T thin), where it died, cause with `file:line`, fair or gap, fix number (see section 5).
"Died at: papers" means the paper search kept 0 papers. "Loop" means the search loop gave only possible steps and `run.py:248` stopped the run.

| Row | Name (organism) | St | Died at | Cause, checked in code | Verdict | Fix |
|---|---|---|---|---|---|---|
| 19 | Methylbutanal (melon) | F | papers, then loop stop | Exact phrase gives 0 hits. Bare name skipped at `inputs/search.py:247`, bare name has 2 hits. A melon paper (20065117) was found and read in the loop but came 8th of 8 in `llm/agent_tools.py:131` (open access sorted first), and its quote was not grounded (`llm/agent_ground.py:67-85`). KEGG: 2-methylbutanal C02223 has only R03894 (EC 4.1.1.72, 0 `cmo` genes) and no map. Possible steps then die at `run.py:248`. | Gap | 1, 2, 5 |
| 30 | Methyl-1-propanol = isobutanol (melon) | F | papers, loop stop | 0 hits for the phrase and for the bare name. KEGG isobutanol C14710 has 0 reactions. Loop `find/reaction/<q>` (`agent_tools.py:175`) searches reaction text, not synonyms, so it returned 0. `run.py:248` stop. | Gap | 1, 2, 4 |
| 33 | Methyl-1-butanol (melon) | F | papers | 2-methylbutanol is not in KEGG. 3-methylbutanol C07328 has R05685/6 (0 `cmo` genes). Nothing proposed. Bare name has 0 hits. | Gap | 2, 4 |
| 34 | Methylpropanal (melon) | F | papers | KEGG has only the oxime and 2-hydroxy-2-methylpropanal. The real aldehyde (isobutanal) is C22919. The stripped name misses it. Bare name has 2 hits but is skipped (`search.py:247`). | Gap | 2 |
| 35 | (4-Hydroxyphenyl)ethanol = tyrosol (Rhodiola rosea) | F | papers, loop stop | Phrase gives 1 hit but was judged not to state steps. Bare name 1 hit, skipped. Rhodiola has no KEGG organism code (`lookup/kegg.py:74-84`), so no gene check is possible. Tyrosol C06044, map00350, R04304 (EC 1.1.1.90), R05083 exist. Payload name lost its opening bracket ("4-hydroxyphenyl)ethanol"); I did not find where. | Gap | 1, 2, 6 |
| 37 | Butanal (Arabidopsis) | F | papers (wrong organism) | Only Medicago papers found, scored 0 by the judge (`search.py:274-283`). KEGG butanal C01412, map00650: every reaction consumes it, 0 `ath` genes. | Fair (unsure) | none |
| 38 | Phenylethanol (tomato) | F | papers (wrong organism), loop stop | Only Arabidopsis papers found. Bare name has 31 hits but is skipped. Loop used code `slv` for tomato (`kegg_map` trusts any 3-4 letter code; tomato is `sly`). KEGG C05853, map00360, only R02611 (EC 1.1.1.90, 0 `sly` genes). The tomato route (AADC, then phenylethylamine, then PAAld, then PE) is known, so the target is reachable. | Gap | 1, 2, 3 |
| 45 | Lactose (Arabidopsis) | F | papers (29 candidates, none state steps) | Plants have no lactose synthase. KEGG C00243 exists, but no plant route. | Fair | 10 |
| 49 | Butanedione = diacetyl (Arabidopsis) | F | papers | Phrase gives 0, bare name has 9 hits, skipped. KEGG C00741, R02855 (EC 1.1.1.303, 0 genes). Plant route is weak; diacetyl is mostly microbial. | Fair (unsure) | 2 |
| 52 | DHPG, 3,4-dihydroxyphenyl-ethanediol (Arabidopsis) | F | frame, then papers | The frame died on HTTP 400: KEGG answers 400 to any query with a comma, encoded or not (tested both; a space gives 200), and `lookup/kegg_parse.py:14-15` `_q` passes it on. No KEGG compound for it. Animal metabolite. | Fair, plus a real bug | 4 |
| 55 | Linamarin (Arabidopsis) | F | papers (7 candidates), loop stop | Cyanogenic glucoside. KEGG C01594, map00460, R03625 (EC 2.4.1.63, 0 `ath` genes). Arabidopsis does not make it. | Fair | 1 |
| 59 | Hexenal (Arabidopsis) | F | papers, loop stop | Phrase 0, bare name 61 hits, skipped. KEGG (3Z)-hexenal C16310, R07870 (no EC, 0 genes), map00592. Arabidopsis HPL1 is real, but KEGG has no gene link for it. | Gap | 1, 2 |
| 64 | Creatine (Arabidopsis) | F | papers (6 candidates) | KEGG C00300: all 5 reactions have 0 `ath` genes. Module M00047 is skipped because `ath` has no gene. Plants do not make creatine. | Fair | none |
| 68 | Hypoxanthine (Arabidopsis) | F | papers (32 hits for bare name, skipped) | KEGG C00262, map00230. R01128, R01770, R01863 have 0 `ath` genes. The loop saw only the first 20 reactions of `ath00230` (`agent_tools.py:36,176`) and repeated `ath00230` 5 times until the repeat stop. | Gap (unsure) | 2, 3, 4 |
| 73 | Methylenebutanedioic acid = itaconate (Arabidopsis) | F | papers (7 candidates), loop stop | KEGG R02243 (EC 4.1.1.6, 0 `ath` genes). No plant route. | Fair | 1 |
| 79 | Lotaustralin (Arabidopsis) | F | papers, loop stop | Cyanogenic glucoside (cassava, Lotus). KEGG C08334, R10037 (0 `ath` genes). Bare name 5 hits, skipped. | Fair for Arabidopsis | 1 |
| 83 | Hydroxypropionate (Arabidopsis) | F | papers (1 candidate), loop stop | KEGG 3-HP C01013, R09286 (EC 6.2.1.36, 0 genes); R01608 consumes it. Not clear if the pathway is plant. | Unsure | 1 |
| 94 | Selenomethionine (Arabidopsis) | F | papers | Phrase 0, bare name 33 hits, skipped. KEGG map00450 and R09365 (EC 2.1.1.13/14, 3 `ath` genes) make selenomethionine, so a gene-backed route exists. | Gap | 2, 3 |
| 97 | Oxo-2-pyrrolidinecarboxylic acid = 5-oxoproline (Arabidopsis) | F | papers | Stripped name finds no compound. Synonym "5-oxoproline" has 18 Europe PMC hits, "pyroglutamate" 7. KEGG C01879, map00480, R02743/R03749 (EC 4.3.2.9, 3 `ath` genes). | Gap | 2, 3 |
| 99 | Oxopropanal = methylglyoxal (Arabidopsis) | F | papers, loop stop | Stripped name finds nothing; "methylglyoxal" has 117 hits. KEGG C00546: R01016 (0 genes), R02529 (8 `ath` genes), R02527 (4), R02530 (3), R09796 (3). Gene-backed routes exist. | Gap | 1, 2, 3 |
| 13 | Palmitoleic acid (Arabidopsis) | T | solid steps few; abstract only | KEGG C08362, map00061, R08162 (EC 3.1.2.14, 3 genes). Duplicate steps because `build/merge.py:211-231` `_same_reaction` needs equal `place` (plastid vs None). | Thin gap | 8, 9 |
| 14 | Dodecanoic acid (Camelina) | T | thin | KEGG C02679, R04014 (12 `csat` genes). Step r2 has no main input and was accepted because `agent_ground.py:96` checks the KEGG reaction's compounds, not the step's own. Duplicates as row 13. | Thin gap | 3, 9 |
| 26 | Indole-3-acetic acid (Arabidopsis) | T | abstract only | KEGG: 7 of 16 reactions touching IAA have `ath` genes. The query strips only L-, D-, DL- (`kegg.py`), so "1h-indole-3-acetic acid" is not matched. Rhea EC 2.6.1.27 was used instead of TAA1's 2.6.1.99. | Thin gap | 3, 8 |
| 32 | Phenylacetaldehyde (Petunia) | T | one step (PAAS) | Petunia has no KEGG code (`kegg.py:74-84`). Short pathway. Duplicates (place). | Short by nature, small gap | 6, 9 |
| 44 | Phenylethylamine (tomato) | T | thin | KEGG C05332, R00699 (EC 4.1.1.28/53, 17 `sly` genes). Step r3 merges NAD+ and NADP+ alternatives into one (`merge.py:211-231`). Loop used wrong code `slp`. | Short, small gap | 3, 9 |
| 46 | Histamine (Arabidopsis) | T | one possible step | KEGG C00388, R01167 (EC 4.1.1.22, 0 `ath` genes). The demotion is correct. | Fair | none |
| 48 | Propanal (Arabidopsis) | T | wrong paper kept | The relevance judge kept an off-topic abstract. Its one solid step (abscisic aldehyde to ABA) belongs to another pathway. | Unsure; judge fault | 11 |
| 56 | Phytol (Arabidopsis) | T | thin | KEGG C01389, no maps; R05618/R09068 (chlorophyllase, 2 genes). | Short | 2 |
| 61 | Galactinol (Arabidopsis) | T | thin | KEGG C01235, R01192 (GolS, 8 genes). One-step pathway. | Short | 3 |
| 63 | Raffinose (Arabidopsis) | T | thin | KEGG C00492, R02411 (RS, 4 genes). | Short | 3 |
| 65 | Dihydroxyphenylacetic acid (Arabidopsis) | T | abstract only | Name is ambiguous. Homogentisate is 2,5-DHPAA; 3,4-DHPAA is not in KEGG. | Unsure | 2, 8 |
| 72 | Xanthine (Arabidopsis) | T | thin | KEGG C00385, R01768/R01769 (XDH, 2 genes). Map paging (`agent_tools.py:176`) hid most of `ath00230`. | Partial gap | 3, 4 |
| 78 | Melibiose (Arabidopsis) | T | thin | KEGG C05402, R02410 (17 genes). | Short | 3 |
| 93 | Glutamyl-cysteine (Arabidopsis) | T | abstract only | KEGG R00894 (1 gene). The Elsevier PDF link answers HTTP 400 (PMID 35202731). | Short | 8 |
| 98 | Homocysteine (Arabidopsis) | T | thin | KEGG C00155, maps 00270/00670/00920. R01286 (CBL, 1 gene) and R00192 (SAHH, 2 genes) are gene-backed routes; R01287 has 0 genes. | Gap | 3 |
| 100 | Prostaglandin E2 (Arabidopsis) | T | thin | Animal compound. KEGG C00584, R02265 (EC 5.3.99.3, 1 `ath` gene). The one solid step PGH2 to PGE2 is a false positive: the EC-gene gate passes on a homolog. | Fair, with a false solid step | 10 |

Leads from the first pass, checked:

| Lead | Result |
|---|---|
| 1 target-name query skipped | True, `search.py:247`. The code comment is wrong: the bare name differs from the phrase "X biosynthesis". |
| 2 OpenAlex 429 stall | True. 95 of 100 rows. `lookup/http.py:86-119`, about 180 s per call. |
| 3 Unpaywall and CORE off | True. 54 and 70 rows. |
| 4 paper order | True, `agent_tools.py:131`. |
| 5 reaction search by text | True, `agent_tools.py:175`. |
| 6 map paging | True, `agent_tools.py:36,176`. |
| 7 possible-only stop | True, `run.py:246-248`. |
| 8 gene absence | Partly true. Real for 55 73 79 83 99 19. Row 64 is fair. |
| 9 NAD+/NADP+ merge | True, `merge.py:211-231`, row 44 r3. |
| 10 row 46 | True, fair. |
| 11 | True, drawing (section 4). |

How the loop's proposed steps were graded (670 distinct steps in 100 rows, `ground_stats.py`):

| Outcome | Steps | Rows |
|---|---|---|
| filled | 183 | 53 |
| stated | 25 | 12 |
| possible: organism gene or EC missing | 120 | 50 |
| possible: no tool showed paper text | 102 | 30 |
| possible: id not returned by a tool | 90 | 12 |
| possible: quote under 6 words | 55 | 11 |
| possible: quote names fewer than two compounds | 25 | 9 |
| possible: quote not in a shown passage | 16 | 11 |
| possible: table text | 8 | 6 |

Another check I made late: row 24 (apple, `mdm`) has 3 `mdm` genes for EC 1.1.1.200 (sorbitol-6-phosphate dehydrogenase) and Arabidopsis has none. So the right route exists for apple.

## 3. Passing rows checked (15)

For each: is the route to the target present, connected and in the right direction; which solid steps are wrong or belong to another pathway.

| Row | Target | Route | Wrong or off-pathway solid steps |
|---|---|---|---|
| 2 | ascorbate | Present, many stated steps, connected. | r23, r63, r64 consume ascorbate. |
| 3 | sucrose | Present: r6 to r7, r25 to r28, r29, plus PlantCyc. | Starch r32 to r34, r42, r44; r13 sedoheptulose. |
| 6 | proline | Present: r11, r12, r13, r2, r67. | r14 peptide to proline; r18, r25 (polyamines); r21, r23, r30, r34, r79 (proline and hydroxyproline breakdown); r62, r63, r64. |
| 8 | ethanol | Present: r2 to r3 (pyruvate, acetaldehyde, ethanol), right direction. | r1 lactate and r5 acetate are side branches; r7, r8 feeders. |
| 9 | D-serine (target picked as "D-Serine") | Present as stated steps with abbreviation names (3-PGA, 3-PHP, Ser). | r34 Ser to D-Ser, r36, r38, r39, r41 to r43 (threonine and homoserine run backwards), r46 (Trp), r35. Duplicates r1/r10, r2/r6/r11, r3/r12/r28, r29/r30 not merged. r47 to r49 plausible. |
| 10 | threonine | Present and in the right direction: aspartate to homoserine to phosphohomoserine to threonine (r3 to r6, r17; r1 is the same last step again). | r13, r15 (threonine breakdown); r2, r72 to r75 (cysteine and methionine side). |
| 24 | glucitol = sorbitol (Malus) | Missing. Only sorbitol-consuming steps (sorbitol to fructose, sorbitol to glucose) are present. G6P to sorbitol-6-P to sorbitol is not. Direction is wrong. | Sucrose steps are off pathway. |
| 39 | nicotinic acid | Missing de novo route (quinolinate to NaMN). Only r1 and r14 make nicotinate. | 18 steps are nicotinate metabolism: glucosides, trigonelline, NAD. |
| 58 | spermine | Present: r1 to r4, r17 to r19. | r29 ornithine to arginine runs the wrong way; acetylation steps off route. |
| 67 | tryptamine | Missing as a solid step. Tryptophan to tryptamine is only possible (dashed). The solid steps are serotonin, melatonin and auxin. | Nearly all of the solid steps. |
| 80 | riboflavin | Present as filled steps r12 to r19. | r12/r15 duplicate (R00425), r15 has the wrong EC 2.7.7.2; r18 EC 2.5.1.9 is riboflavin synthase, not lumazine synthase (2.5.1.78); r9/r10 duplicate. |
| 85 | nicotinamide | Salvage only: r19, r21 and r53 make it. | r1 NAM to NA is consumption; sirtuin steps r28, r29 are junk. |
| 88 | uric acid | Present: xanthine to uric acid (r3), hypoxanthine to xanthine (r13), stated (EC 1.2.3.2 is obsolete). | r4/r15 duplicates; r23 off route. |
| 90 | galactose | Missing in effect. All 10 solid steps that make galactose are hydrolyses (melibiose, raffinose, lactose, melibiitol, 3-galactosylglycerol, epimelibiose, galactan, stachyose). Lactose and melibiitol do not occur in plants. They come from map00052 and were filled by "gene for the EC". | These 10. |
| 96 | citrulline | Present: ornithine + carbamoyl-P to citrulline (r3, r32 duplicate). | r26 arginine to citrulline + NO is doubtful in Arabidopsis; r16, r17, r20 off route (r20 "glycolate -> glycolate oxidase" is junk). |

The target-matching script failed or mis-picked on rows 2, 3, 8, 9, 24, 39, 58, 67, 80 and 85, so those rows were judged from their step lists. The orchestrator re-read rows 10, 24, 39, 67, 85, 90 and 96 against the row's real name.

Why rows 6 and 10 have so many possible steps (69 and 66):

- Which stage added them: the KEGG module (M00015 or M00018) gave 3 or 4 steps. The KEGG map frame (map00330 or map00260) added 48 steps. The search loop and the connect step added the rest.
- Which rule held them: a map step is `sure` only if it is on the route, chained (`grow`), or in a class map (`kegg.py:236-352`). Gene-backed off-route reactions and the first 25 gene-less reactions (`MAP_CAP`, `kegg.py:160-165`) stay `possible`. The loop's organism check and quote check held the others.
- Row 6 (69): 4 paper only, 16 gene-backed but not chained, 34 map reactions with no gene text, 12 held with no gene in the organism, 2 with no EC, 1 common sense.
- Row 10 (66): 21 gene-backed but not chained, 42 map, 1 no gene, 2 common sense.
- How many are real: about 0 to 2. The real route is already solid. In row 10, r56 duplicates r17 and r47 is ornithine cyclodeaminase, which plants lack.

The rule holding them is working as designed. The harm is in the solid wrong steps listed above, not in the dashed ones.

## 4. Drawings

Scripts and PNGs: `C:/t/slimfetch/plantfail/b/` (`check.py`, `check.json`, `render.py`, `crop.py`, `png/`). Code read first: `slim/t2pw_slim/out/drawing.py`, `out/sbml.py`, `vendor/diagram/render.py` (merge rules at 372-400, 470-510; dash at 3238; hide-regulation at 3566).

### Designed behaviour (not faults)
- Cofactor copies: a side molecule is redrawn on every step that uses it (dashed small box). One compound id has several boxes.
- The renderer draws identical steps once (same substrates, products, area, direction): the junction `data-k` lists all merged ids, tooltip says "also stated as". 8 rows have one merged pair: 4 18 27 29 36 54 84 91. A step in a tissue place (kind `tissue`) counts as "no area", so it can merge with a step that has no place (row 4: r3 + r6).
- Summary steps (`summary_of`, 13 rows) are hidden in the SVG and the SBML; their chain is drawn.
- `DRAW_MAX = 40` (drawing.py:17): above 40 steps all possible steps are left out of the drawing. 13 rows: 2 3 5 6 9 10 12 16 20 43 85 90 96.
- Regulation links: a hide/show toggle; the SVG root names the hidden keys in `data-hidden`.
- Possible steps are left out of the SBML (D1), so SBML steps are fewer than SVG steps by design.

### Script result, 80 rows with an SVG
Parsed SVG (first view), pathway.json, pathway.sbml for every row. Checks: step set, participants per step, enzymes, arrow side (sub in, prod out, cross-checked by path end points: 4330 reaction edges), reversible arrowheads, dash against status, transport end compartment, regulation count, entity set and names, SBML step set, reactants, products, modifiers, stoichiometry, place, species use. Hand check: I opened rows 4, 18, 2, 6, 44, 81, 88 to rule out parser errors. My first pass raised false alarms for (a) `data-k` carrying several merged ids, (b) the chip text under a node, (c) nucleic-acid polygons, (d) transport boxes not touching the lines. All four were parser errors and are fixed in `check.py`.

Clean on all 80 rows (0 mismatches):
- SVG steps = payload steps (after merging and the cap), 80/80.
- Inputs, outputs and enzymes per step equal payload; no arrow pointing the wrong way; transport ends sit in the stated compartments.
- Dashed if and only if every copy of a reaction is `possible`, 80/80. This is for reactions; transports are fault 1.
- SBML: exactly the non-possible, non-summary steps (80/80); reactants, products, modifiers, stoichiometry, place, reversible flag, transport direction all equal payload; no possible step present; no unused species; every SBML species is in the SVG.
- Regulation counts match `data-hidden` and the toggle text (row 2: 6 of 7, the 7th targets a possible step cut by the cap).

### Faults and gaps found
1. **Possible transports are not drawn dashed.** Seen in 6 rows: 7 29 51 60 69 77 (checked again by the orchestrator). Rows 3 5 6 16 also hold a possible transport, but the step cap leaves it out of their drawing. `to_drawing_model` sets `provenance="possible"` (drawing.py:169-171), but the renderer only dashes reactions (render.py:430, 3238) and the CSS has no `prov-possible` rule (diagram.css:197-199). They look like stated steps; only the hover text says "possible". SBML correctly leaves them out. Fix: add `.dg .jn.prov-possible rect` and the `xin/xout` edges dash in CSS or set `poss` on transport edges (small, low risk, vendored file, so a note in the vendor README). Part of "dashed iff possible".
2. **The cap is declared only in the HTML and notes, not in `pathway.svg`.** 13 rows (above). Title text "[N dashed steps of M not drawn]" goes to `pathway.html` only (drawing.py:225, 235). The SVG file has `<title>b</title>`. Anyone using the SVG alone sees no sign that most steps are missing. Worst: row 10 draws 13 of 79, row 6 23 of 93, row 12 11 of 44, row 85 20 of 66, row 90 22 of 62, row 43 23 of 69. Fix: write the same sentence into the SVG title and a visible caption (small). Also the code comment at drawing.py:226-227 and the docstring at line 6 say the SBML "holds every step"; it does not (sbml.py:108). Fix the wording.
3. **Capped rows show a main route without its dashed steps, so a drawing can look complete when it is not.** Whole routes that are `possible` only vanish. Job 49 (possible-only runs kept) makes this more common. Fix: raise `DRAW_MAX` for the spine style or draw possible steps in a second, smaller pass (medium; renderer cost grows steeply, job 29 saw 19 min at 55 steps). Unsure of the cost today, not measured.
4. **Truncated transport caption in the drawing**: "Mitochondrion → location not stat..." (row 6, T2 and T3, seen in the PNG). Same ellipsis text in rows 1 18 36 77 85 (script). The renderer clips the caption. Fix: widen or wrap the caption (renderer, small).
5. **Legend clipped on narrow drawings**: the "dashed = side molecule..." line runs off the right edge (seen in row 61; script estimate says 14 rows: 2 10 12 14 24 40 41 46 56 61 65 78 87 91, rows 2 10 12 24 are wide so probably false, treat as the narrow ones: 14 46 56 61 65 78 87 91). Fix: size the canvas to the legend width (small).
6. **Place treatment differs between drawing and SBML.** A step whose place is a tissue (kind `tissue`) is drawn under "location not stated" (drawing.py:88-90) but the SBML makes a compartment of it (sbml.py:110-129). Row 3: 1 kept step. Small effect, but the two files disagree. Fix: in `write_sbml` map tissue places to NOWHERE (small, low risk).
7. **Name "unknown" is shown as "Unknown protein"** in the SVG for a protein or compound named `unknown` (rows 4 p17, 7 p21, 88 c28 which is a compound). JSON and SBML keep "unknown". Cosmetic; the real fault is the placeholder element itself.
8. **Transport with the same place on both ends** (9 rows: 1 5 7 18 36 39 85 88 95): the line is a hook from a molecule back to itself. The renderer labels it "same place on both sides" (row 39), so it is designed, but it carries no information. Fix: do not create such a transport, or hide it (pipeline, not drawing).
9. **Payload compounds drawn nowhere**: 1108 entity entries across 14 rows are in no drawn step (only in cut possible steps, or in no step; row 92 is not capped and has some). They stay in pathway.json, not in SBML. Informational.
10. **Edge start points off the junction box by 15 to 31 px**: 25 of 4330 edges in 13 rows (5 15 21 31 36 42 43 44 51 57 60 70 88), always cofactor lines leaving a junction that has a "place" badge. I did not see it as a visible fault in the PNGs I opened (row 44 not rendered at that spot). Unsure; low priority.

### Pictures looked at (22 PNG, headless Edge, dark theme, read with the Read tool)
Rows 6 10 2 3 8 24 39 58 67 80 1 4 7 44 51 13 26 48 61 72 98 85. Rows 1 4 7 44 51 85 were rendered but I did not open them one by one (time); 17 opened, of those the full-size crops were for 6, 10, 2, 58. Thin rows 13 48 61 72 26 98 opened as one montage.
- Row 6: readable at full size (2783 x 3480 px), but the overview is not legible; long lines run 3000 px between T2/T3 and their molecules; truncated caption (fault 4); a line grazes the "Mitochondrion" chip under proline; R8 box floats off the chain.
- Row 10: only 13 of 79 steps drawn (fault 3); two "1x" pills and two arrowheads stack on the cysteine box bottom.
- Row 2: dense; three arrowheads stack on "ascorbate"; two boxes both named L-galactono-1,4-lactone (two compartments); lines cross within 5 px of box edges but none through a box.
- Row 3: very dense, long lines; neighbour steps faded as designed (R13 hard to read).
- Row 58: six red inhibition lines run along each other into NATA1 and overlap its edges; readable at full size.
- Row 67: many faded neighbour steps (R25 to R31); readable only at full size.
- Rows 8 and 24: clean, no overlap. Row 39: clean except a faded T3 and hook captions. Row 80: clean.
- Thin rows (13 72 98 48 61 26): clean; row 13 and 98 draw the same enzyme step twice (dashed in "location not stated", solid in the named place) because the places differ. Row 61 legend clipped (fault 5).
- No overlap of a label by another box found anywhere; text size is 11 to 13 px at 1:1, so large rows (width over 2500 px) are not readable unless zoomed.

### Not checked
Row 1 4 7 44 51 85 PNGs not opened. Light theme not rendered. Interactive toggle (show/hide regulation, second view) not rendered; only checked that both views hold the same steps (they do). Entity labels beyond the first title line, and pathway.html, not compared. SBML layout and annotations not read. No headless browser is left running (each call ended by itself).

## 5. Ranked fix plan

Sizes and row counts are estimates unless said otherwise. "Risk" is the risk of adding wrong solid steps.

| Rank | Fix | Rows helped | Files | Size | Risk | How I know |
|---|---|---|---|---|---|---|
| 1 | Stop on possible-only runs no more (Job 49a) | 19 30 35 38 55 59 73 79 83 99 (10 rows get dashed drawings; 55 73 79 are fair, so mostly 7) | `run.py:246-248` | small | None for solid steps; adds dashed steps only | Measured: these 10 rows hold possible steps and stop at line 248 |
| 2 | Search by bare target, ChEBI synonyms and locant variants | 19 34 35 38 49 59 68 79 94 97 99, thin 56 65 | `inputs/search.py:230-247`, `inputs/target.py:29-56` | small to medium | Low to moderate. The judge and the quote checks still gate. Row 48 shows the judge can keep an off-topic paper | Measured: hit counts per row (section 2); relevance not read |
| 3 | KEGG map by the target compound (Job 49b), with gene check | 38 68 94 97 99, thin 13 14 26 44 61 63 72 78 98 (about 15 rows, estimate) | `lookup/kegg.py` `_frame` | medium | Moderate. Rows 45, 90, 100 show the EC-gene gate lets in solid false positives. Keep neighbours `possible` unless on route with a gene | Measured: compound ids, maps and gene counts per row |
| 4 | Fix the `kegg` tool: name to compound id to reactions, page past `MAP_HITS=20`, never send comma or colon | 30 33 52 68 72, plus about 18 rows whose loop `kegg` calls got HTTP 400 | `lookup/kegg_parse.py:14-15`, `llm/agent_tools.py:36,175-176` | small | Low | Measured: HTTP 400 test, 18 rows, repeat stop in row 68 |
| 5 | Grounding: show wider passages or let a quote span windows; allow stating from an abstract the run already read | 19 and about 30 rows with "no tool showed text" | `llm/agent_tools.py` `read_paper`, `llm/agent_ground.py:67-85` | medium | Moderate: more stated steps | Measured: 102 steps in 30 rows; effect is estimate |
| 6 | Fallback organism code for species with no KEGG code | 35 32 | `lookup/kegg.py:74-84` | small | Moderate: gene check against a relative | Measured: no code for Rhodiola or Petunia |
| 7 | Skip OpenAlex after a 429, or with no key | all rows (saves 180 to 360 s per row) | `lookup/http.py:86-119` | small | None, steps do not change | Measured: 95 of 100 rows |
| 8 | Set `UNPAYWALL_EMAIL` and `CORE_API_KEY`; handle Elsevier links | 13 26 32 44 48 65 93 (abstract-only) | env setup, `inputs/` fetchers | small | Moderate: full text gives more stated steps | Measured: 54 and 70 rows skipped; Elsevier 400 seen on 93 |
| 9 | Merge duplicates when place is None vs a place, and reject steps with no main input | 13 14 32 9 80 88 96 | `build/merge.py:211-231`, `llm/agent_ground.py:96` | small | Low | Read in code and in the step lists |
| 10 | Plausibility gate for animal-only targets and for EC-gene passes on homologs | 100 45 90 | `kegg.py` (map step `sure` rules) | medium | Low | Rows 100 and 90 show solid false positives |
| 11 | Relevance judge: reject off-topic abstracts | 48 | `inputs/search.py:274-283` | small | Low | One row |
| Drawing 1 | Say in the SVG how many dashed steps the cap left out | 2 3 5 6 9 10 12 16 20 43 85 90 96 | `out/drawing.py:225` | small | None | Checked in the SVG files |
| Drawing 2 | Draw possible transports dashed | 7 29 51 60 69 77 | `vendor/diagram` is not edited by rule, so pass it from `out/drawing.py` or add CSS outside it | small | None | Checked in the SVG files |
| 12 | Fix wrong stop text when there were 0 papers; fix lost "(" in row 35 | all failed rows (clarity) | `run.py:211-221` | tiny | None | Read in code; bracket origin not found |

Job 49 coverage:

- 49a (keep possible-only runs) is fix 1. Estimated effect: 10 failed rows become dashed drawings. The other 10 failed rows (33 34 37 45 49 52 64 68 94 97) stay failed, because the loop proposed nothing.
- 49b (map by target compound) is fix 3. It covers about 15 rows by estimate. It cannot help a row whose shortened name matches no KEGG compound. The first count put 94 on that list and in fix 3; 94 (selenomethionine, C05335, map00450) does resolve. 97 and 99 resolve only through a synonym (5-oxoproline C01879, 2-oxopropanal C00546), so they need the name part of fix 2. Job 49's own measurement replaces this estimate.
- I did not read the Job 49 worktree, so this is from the brief only.

What is left after Job 49, ranked: fix 2 (largest gain, 9 or more failed rows), fix 4 (small, cleans 18 rows of errors), fix 7 (pure time saving), fix 9 and 10 (cut wrong solid steps), fix 5, 8, 6, 11, 12.

Rows that no fix should rescue (fair): 45 55 64 73 79 52 46 100, and likely 37 49.

## 6. What I did not check

- Drawings: 16 of 80 were looked at as pictures; the rest only by script. Light theme and `pathway.html` were not checked.
- Paper text and quotes. By rule I did not read them, so grounding failures are inferred from the reason strings only.
- Whether the 14 skipped bare-target searches return a relevant paper. I counted hits only.
- ChEBI synonyms for the 16 rows with no exact KEGG name.
- Job 49 code. Its worktree was not touched, so section 5 coverage is an estimate.
- PlantCyc and AraCyc directly, and the Plant Reactome content for row 98.
- Where row 35's opening bracket is lost. I ruled out `llm/schema.py` and `build/merge.py name_key`; `llm/agent_pick.py` and step parsing are not cleared.
- The real organism of each PathBank pathway. The batch ran 81 rows against Arabidopsis.
- Direction of KEGG reactions. My gene counts (`survey.py`) count both sides of an equation, so they are rough.
- Rows 2, 3, 67 and 85 targets: judged from step lists only.
