# Job 37: are we missing information, or not using what we have? (report only)

Run: final33 (188/292 found, 300 extras). Method: `C:/t/slimfetch/j37/dossier.py` (per miss: every run step of any status with those compounds, paper co-mention, raw LLM extraction, KEGG candidates and the pulled map/module listing, agent ids), `rawsteps.py`, `agent_tally.py`, `extras.py`, `sim.py` (replay, no network). KEGG answered from `slim/.cache` only (plus one cached Rhea query set). No code, no commits, no pipeline runs.

Bucket meaning used: (a) not in any fetched paper text or DB result of that run; (b) a fetched result lists it (map or module listing, agent reply) but no step was made; (c) a step exists in the run but is `possible` (or corrupted) because of a named gate; (d) the run has it and score.py or the gold does not match (names, ids, direction, lumped or odd gold step).

## 1. Bucket counts

**Total 104: (a) 46, (b) 9, (c) 34, (d) 15.**

misses.py labels for comparison: db_not_pulled 62, not_in_text 21, other 13, finer_split 5, scorer_miss 2, id_mismatch 1. Main corrections: 22 of the 62 `db_not_pulled` are already a possible step (c); 9 `not_in_text` and `other` rows are really (d) name or id mismatches (omega3 ETA and 24:6, spermidine dcAdoMet, carotenoid isomers); `finer_split` b6 are (c) kegg_split gates; folate `finer_split` are (d) direction.

| row | missed | a | b | c | d |
|---|---|---|---|---|---|
| caffeine | 3 | 0 | 0 | 3 | 0 |
| spermidine | 2 | 1 | 0 | 0 | 1 |
| carotenoid | 9 | 1 | 2 | 3 | 3 |
| carnitine | 1 | 1 | 0 | 0 | 0 |
| taurine | 2 | 1 | 0 | 1 | 0 |
| histamine | 7 | 1 | 0 | 4 | 2 |
| urea | 4 | 4 | 0 | 0 | 0 |
| heme | 9 | 0 | 2 | 7 | 0 |
| glutathione | 3 | 3 | 0 | 0 | 0 |
| folate | 9 | 3 | 0 | 3 | 3 |
| cysteine | 2 | 1 | 1 | 0 | 0 |
| b6 | 6 | 0 | 0 | 5 | 1 |
| omega3 | 9 | 7 | 0 | 0 | 2 |
| kdo | 1 | 0 | 0 | 0 | 1 |
| plastoquinol | 1 | 1 | 0 | 0 | 0 |
| phaseic | 7 | 5 | 1 | 1 | 0 |
| pantothenate | 3 | 0 | 0 | 2 | 1 |
| ketone | 1 | 0 | 0 | 1 | 0 |
| phytanic | 3 | 2 | 0 | 1 | 0 |
| sulfate | 7 | 6 | 1 | 0 | 0 |
| pterin | 6 | 4 | 1 | 1 | 0 |
| farnesene | 2 | 2 | 0 | 0 | 0 |
| galactose | 1 | 0 | 0 | 0 | 1 |
| epoxysqualene | 3 | 1 | 0 | 2 | 0 |
| phylloquinol | 3 | 2 | 1 | 0 | 0 |
| **total** | 104 | 46 | 9 | 34 | 15 |

Gates behind the (c) misses: kegg_promote not_chained 14; kegg_promote no_gene / EC-less 11; agent_ground (certainty, organism, no EC) 4; kegg_split only-possible 2; gap_papers 'unclear' 1; name join collapse 1; kegg._frame module organism 1.

Systemic findings behind (a), (b), (c):

- Agent loop (all 32 runs, `agent_tally.py`): 354 tool calls, 105 identical repeats (30%), 105 empty replies (30%). Examples: heme asked `hsa00220` (arginine biosynthesis) 4 times, urea asked `hsa00190` (oxidative phosphorylation) 8 times, pterin repeated one Rhea query 9 times, phytanic 14 of 20 calls were repeats. The model recalls KEGG map ids wrongly and the `kegg` tool does not resolve a map name.
- 17 agent steps carry a tool-returned id and no failed check but stay `possible` because the model wrote certainty 'possible' (`llm/agent_ground.py` ground(): `if st.certainty == "possible" or not (stated or filled)`). 167 more are held for a stated reason (quote not in a shown passage 15, id line names none of the step's compounds 11, no EC 8, organism gene check, steps cited by step number such as 'R1' ~25).
- `lookup/kegg.py _frame` for a map: reactions with an organism gene by EC are `ok`; of the rest only the first MAP_CAP=25 are taken. EC-less reactions (19 of the 63 in job 33) are never `ok`, so they are at best possible.
- `kegg_promote` only fires for a bridge between two STATED steps. A by-name run (no paper) has no stated step, so nothing is promotable there (pantothenate r10, r12; taurine; epoxysqualene).

## 2. One line per miss

Format: index, row, gold step, bucket, evidence / gate. Run step ids are from `slim/runs/set-<key>-20261219-2*/pathway.json`.

- #0 **caffeine** | 5-Acetylamino-6-formylamino-3-methyluracil -> 5-Acetylamino-6-amino-3-methyluracil | **(c)** run r19 possible (KEGG map00232 R07941 + agent). No EC, so `lookup/kegg.py _frame` cannot call it `ok`; `lookup/kegg_promote.py promote` skips it (agent evidence is not 'plain'); `llm/agent_ground.py ground/check_id` organism rule 'no EC number is known'. Paper names AFMU only.
- #1 **caffeine** | Theophylline + NADH + Oxygen -> 1-Methylxanthine + NAD + Water + Formaldehyde | **(c)** run r29/r30 possible: agent steps whose compounds are fused names ('Theophylline + NADH + H+ + Oxygen', 7 such steps, caffeine only); gate `llm/agent_ground.py ground/check_id` check_id organism ('hsa has no gene for EC 1.14.13.179', a bacterial EC; human CYP1A2 does it). R07975/76 are in agent ids.
- #2 **caffeine** | 7-Methylxanthine + Oxygen + Water -> 7-Methyluric acid + Hydrogen peroxide | **(c)** run r14 possible (map R07979, EC 1.17.3.2, hsa 7498). `lookup/kegg_promote.py promote` run[kegg_promote].not_chained: 7-methylxanthine is made only by possible steps, so it is no bridge between STATED steps.
- #3 **spermidine** | Adenosine triphosphate + L-Methionine + Water -> S-Adenosylmethionine + Phosphate + Pyrophosphate | **(a)** Not in the paper (only 'S-adenosylmethionine decarboxylase'); the row found no KEGG module or map (name 'Spermidine and spermine biosynthesis') and no backbone. KEGG R00177 exists but was never fetched.
- #4 **spermidine** | S-Adenosylmethionine + Hydrogen Ion -> S-Adenosylmethioninamine + Carbon dioxide | **(d)** run r2 stated 'AdoMet -> dcAdoMet'. Compound dcAdoMet has no ChEBI/KEGG id and no synonyms, so it never meets gold 'S-Adenosylmethioninamine'. Pipeline lookup gap (abbreviation not expanded).
- #5 **carotenoid** | Phytofluene + Plastoquinone 9 -> (9-cis,9'-cis)-7,7',8,8'-Tetrahydro-psi,psi-carotene + plastoquinol-9 | **(a)** Paper (light regulation) names phytoene/lycopene only; KEGG map00906 has other isomer intermediates (run r42/r43 15,9'-dicis-phytofluene). No source has the gold's 9,9'-dicis intermediate.
- #6 **carotenoid** | (9-cis,9'-cis)-7,7',8,8'-Tetrahydro-psi,psi-carotene + Quinone -> Neurosporene + Hydroquinone | **(d)** run r45 filled '9,9'-dicis-zeta-carotene + quinone -> 7,9,9'-tricis-neurosporene' (KEGG R09656). Same chemistry, isomer names differ from gold.
- #7 **carotenoid** | Violaxanthin -> 9-cis-Violaxanthin | **(c)** run r55 possible (map00906 R06950 + agent). No EC: `lookup/kegg.py _frame` not `ok`; `llm/agent_ground.py ground/check_id` 'no EC number is known'.
- #8 **carotenoid** | 9-cis-Violaxanthin + NAD -> abscisic aldehyde + Hydrogen Ion + NADH | **(d)** Gold lumps NCED + ABA2 in one step. Run has both: r18 9-cis-violaxanthin -> xanthoxin (R06953) and r19 xanthoxin -> ABA-aldehyde (R06954), both filled. Scorer wants one step.
- #9 **carotenoid** | abscisic aldehyde -> Abscisic alcohol | **(c)** run r59 possible; R06958 has no EC/KO: `lookup/kegg_promote.py promote` no_gene.
- #10 **carotenoid** | Abscisic alcohol -> Abscisic acid | **(c)** run r60 possible; R06959 no EC/KO: `lookup/kegg_promote.py promote` no_gene.
- #11 **carotenoid** | 8'-hydroxyabscisate -> phaseic acid | **(b)** R07576 is in the pulled map00906 listing (link/rn), never a step: `lookup/kegg.py _frame` takes only gene-backed reactions plus the first MAP_CAP=25 of the rest. EC-less, so a step would still be possible.
- #12 **carotenoid** | phaseic acid -> Dihydrophaseic acid | **(b)** R07577, same as above (map00906 listing, not taken: MAP_CAP in `lookup/kegg.py`; EC-less).
- #13 **carotenoid** | Abscisic acid + β-D-Glucose + Hydrogen Ion -> abscisic acid glucose ester + Water | **(d)** Direction: run r47 filled is the hydrolysis ABA-GE + H2O -> glucose + ABA (KEGG R09723, EC 3.2.1.175, ath gene; taken by the class-map rule). Gold writes the condensation (R07575, EC 2.4.1.263, no ath gene).
- #14 **carnitine** | L-Lysine + S-Adenosylmethionine -> N6,N6,N6-Trimethyl-L-lysine + S-Adenosylhomocysteine | **(a)** Paper mentions lysine and trimethyllysine, not the step. KEGG has no free-lysine reaction (protein methylation). Reactome frame gave 4 other steps.
- #15 **taurine** | L-Cysteine -> Cysteamine + Carbon dioxide | **(a)** Not in map00430 as a reaction joining cysteine and cysteamine; by-name run, no paper.
- #16 **taurine** | 3-Sulfinoalanine -> Cysteic acid | **(c)** run r15 possible, written cysteate -> sulfinoalanine (KEGG R02434 direction, opposite to gold). No EC: `lookup/kegg_promote.py promote` no_gene; also `lookup/kegg.py _frame`.
- #17 **histamine** | Adenosine triphosphate + L-Histidine + β-Alanine -> Adenosine diphosphate + Phosphate + Carnosine | **(c)** run r16 possible with KEGG R01164 (hsa 57571) and a paper quote from PMID 37771070. Note: 'the paper that gave it calls it unclear, so it stays possible'. Gate `llm/gap_papers.py` (gap search) and `lookup/kegg_promote.py` `_plain` (a paper quote excludes the step).
- #18 **histamine** | L-Histidine + S-Adenosylmethionine -> 3-Methylhistidine + S-Adenosylhomocysteine | **(c)** run r31 possible (R01159, partial EC 2.1.1.-). `lookup/kegg_promote.py promote` no_gene (partial EC is no gene check). Stated steps r2/r3 are actin/RPL3 methylation, not free histidine.
- #19 **histamine** | 1-Methylhistamine + Water + Oxygen -> Methylimidazole acetaldehyde + Ammonia + Hydrogen peroxide | **(c)** run r25 possible (R04674, hsa 4128/4129). `lookup/kegg_promote.py promote` not_chained.
- #20 **histamine** | Methylimidazole acetaldehyde + NADP + Water -> Methylimidazoleacetic acid + NADPH + Hydrogen Ion | **(c)** run r26 possible (R04996, hsa 218/221/222). `lookup/kegg_promote.py promote` not_chained.
- #21 **histamine** | 4-Imidazolone-5-propionic acid -> Urocanic acid + Water | **(d)** Gold direction is reversed: histidine degradation runs urocanate + H2O -> 4-imidazolone-5-propionate. Run r9 filled has KEGG R02914 in that direction. Gold step is odd.
- #22 **histamine** | Adenosine triphosphate + L-Histidine + tRNA(His) -> Adenosine monophosphate + Pyrophosphate + L-Histidyl-tRNA(His) | **(a)** tRNA charging (KEGG R03655, map00970) is not in M00045 or map00340; paper does not mention tRNA.
- #23 **histamine** | Adenosine triphosphate + L-Histidine + tRNA(His) -> Adenosine monophosphate + Pyrophosphate + L-Histidyl-tRNA(His) | **(d)** Gold lists the His-tRNA ligase step twice (duplicate of the previous gold step); one is not a separate step.
- #24 **urea** | L-Alanine + Oxoglutaric acid -> L-Glutamic acid + Pyruvic acid | **(a)** Transaminase is in KEGG maps not pulled (urea cycle module M00029 only). Agent asked for 'hsa00190' (oxidative phosphorylation) 8 times, 9 of 10 replies empty.
- #25 **urea** | L-Glutamine + Water -> L-Glutamic acid + Ammonia | **(a)** As above (glutaminase).
- #26 **urea** | L-Glutamic acid + Water + NAD -> Oxoglutaric acid + Ammonia + NADH | **(a)** As above (glutamate dehydrogenase).
- #27 **urea** | L-Aspartic acid + Oxoglutaric acid -> Oxalacetic acid + L-Glutamic acid | **(a)** As above (AST). Paper mentions aspartate but no step.
- #28 **heme** | Uroporphyrinogen III -> Uroporphyrin III | **(c)** run r48 possible; R03195 EC-less: `lookup/kegg_promote.py promote` no_gene.
- #29 **heme** | Hydroxymethylbilane -> Uroporphyrinogen I | **(c)** run r46 possible; R03166 EC-less: `lookup/kegg_promote.py promote` no_gene.
- #30 **heme** | Uroporphyrinogen I -> Coproporphyrinogen I + Carbon dioxide | **(c)** run r28 possible (R04972, EC 4.1.1.37, hsa 7389). `lookup/kegg_promote.py promote` not_chained: uroporphyrinogen I is off the stated chain (isomer I side branch).
- #31 **heme** | Coproporphyrinogen I -> Coproporphyrin I | **(b)** R04973 in the pulled map00860 listing (175 reactions), never a step: `lookup/kegg.py _frame` MAP_CAP (note: '124 more reactions ... were not taken'); EC-less.
- #32 **heme** | Uroporphyrinogen I -> Uroporphyrin I | **(b)** R04971, same as above.
- #33 **heme** | Coproporphyrinogen III -> Coproporphyrin III | **(c)** run r27 possible reads 'Coproporphyrinogen III + O2 -> Coproporphyrinogen III + H2O2' (R04178): the name join in `lookup/kegg.py` `known()` (build/name_join) folded coproporphyrin III into coproporphyrinogen III. `lookup/kegg_promote.py promote` then wrong_direction.
- #34 **heme** | Fe2+ + Hydrogen + Oxygen -> Fe3+ + Water | **(c)** run r15 possible (R00078 ferroxidase, hsa 1356/2395/2495). `lookup/kegg_promote.py promote` not_chained.
- #35 **heme** | Bilirubin + Uridine diphosphate glucuronic acid -> Bilirubin diglucuronide + Uridine 5'-diphosphate | **(c)** run r21 possible (R02389, hsa UGT1A). `lookup/kegg_promote.py promote` not_chained. Paper has no bilirubin conjugation.
- #36 **heme** | Bilirubin diglucuronide + Water -> Urobilinogen + Alcohol | **(c)** run r29 possible (R04979). `lookup/kegg_promote.py promote` not_chained.
- #37 **glutathione** | Glutathione + Bromomethane -> S-(methyl)glutathione + Hydrogen bromide | **(a)** Not in M00118/map00480 listing; paper does not mention bromomethane. KEGG R07113 exists (hsa gene) but was never fetched.
- #38 **glutathione** | S-(methyl)glutathione + Water -> L-Glutamic acid + Methyl-S-Cysteinylglycine | **(a)** PathBank-only methyl-bromide detox step; no KEGG reaction; not in paper.
- #39 **glutathione** | Methyl-S-Cysteinylglycine + Water -> Methyl-S-cystein + Glycine | **(a)** As above.
- #40 **folate** | Tetrahydrofolic acid + NADP -> Dihydrofolic acid + NADPH | **(d)** Gold writes DHFR as THF + NADP -> DHF + NADPH (the reverse of the enzyme). Run r11 stated DHF -> THF cites R00936/R00939. Direction-sensitive scorer.
- #41 **folate** | 10-Formyltetrahydrofolate + Hydrogen Ion -> 5,10-Methenyltetrahydrofolic acid + Water | **(c)** run r25 possible (R01655, hsa MTHFD1), written methenyl -> 10-formyl (opposite to gold). `lookup/kegg_promote.py promote` not_chained.
- #42 **folate** | N5-Formyl-THF + Adenosine triphosphate -> 5,10-Methenyltetrahydrofolic acid + Adenosine diphosphate + Phosphate | **(c)** run r28 possible (R02300/R02301 merged, hsa 275 / 100528021). `lookup/kegg_promote.py promote` not_chained.
- #43 **folate** | 5,10-Methenyltetrahydrofolic acid + NADPH -> 5,10-Methylene-THF + NADP | **(d)** Run r54 filled has methylene-THF + NAD+ -> methenyl-THF + NADH (Rhea 22892 from the agent); r22 possible has the KEGG R01218 direction. Gold goes the other way with NADPH.
- #44 **folate** | 5-Formiminotetrahydrofolic acid -> 5,10-Methenyltetrahydrofolic acid + Ammonia | **(c)** run r29 possible (R02302, hsa 10841). `lookup/kegg_promote.py promote` not_chained.
- #45 **folate** | Tetrahydrofolic acid + L-Glutamic acid + Adenosine triphosphate -> Tetrahydrofolyl-[Glu](2) + Adenosine diphosphate + Phosphate | **(a)** Polyglutamylation (R04241) is in KEGG map00790 not pulled; the paper mentions polyglutamates only as dietary folate.
- #46 **folate** | Tetrahydrofolyl-[Glu](2) + Adenosine triphosphate + L-Glutamic acid -> Tetrahydrofolyl-[Glu](n) + Adenosine diphosphate + Phosphate | **(a)** As above.
- #47 **folate** | Tetrahydrofolyl-[Glu](n) + Water -> Tetrahydrofolyl-[Glu](2) + L-Glutamic acid | **(a)** As above (R04242 hydrolase).
- #48 **folate** | 5,10-Methenyltetrahydrofolic acid + NADH -> 5,10-Methylene-THF + NAD | **(d)** Same as 43: run r54 filled and r22 possible hold the reverse direction.
- #49 **cysteine** | 3-Sulfinylpyruvic acid + Water -> Pyruvic acid + Sulfite | **(b)** R04861 is in the M00338/map00270 listing, never a step: `lookup/kegg.py _frame` MAP_CAP (cysteine map added 64 steps); EC-less.
- #50 **cysteine** | L-Cysteine + Adenosine triphosphate + tRNA(Cys) -> L-Cysteinyl-tRNA(Cys) + Adenosine monophosphate + Pyrophosphate | **(a)** tRNA charging is not in map00270/M00338; not in paper.
- #51 **b6** | 4-Pyridoxic acid -> 2-Methyl-3-hydroxy-5-formylpyridine-4-carboxylate | **(c)** run r24 possible (R02993, EC 1.1.99.42, KEGG has no hsa gene). `lookup/kegg.py _frame` and `lookup/kegg_promote.py promote` no_gene.
- #52 **b6** | 2-Methyl-3-hydroxy-5-formylpyridine-4-carboxylate -> 3-Hydroxy-2-methylpyridine-4,5-dicarboxylate | **(c)** run r29 possible, written reverse (R04524, no hsa gene). `lookup/kegg_promote.py promote` no_gene.
- #53 **b6** | Glycolaldehyde -> Pyridoxine | **(c)** run r37 possible; R05840 EC-less: `lookup/kegg_promote.py promote` no_gene.
- #54 **b6** | Pyridoxine 5'-phosphate + Water -> Pyridoxine + Phosphoric acid | **(d)** Run r12 filled is pyridoxine + ATP -> PNP (R01909) with R01911 merged as an alternative; map reactions are kept in KEGG's written direction (`lookup/kegg_map.py grow`), gold has the phosphatase direction.
- #55 **b6** | Pyridoxamine 5'-phosphate + Water + Oxygen -> Pyridoxal 5'-phosphate + Ammonia + Hydrogen peroxide | **(c)** run r7 possible: `lookup/kegg_split.py` splits the lumped PM -> PLP (r2) into R00277 but marks it only possible because 'neither the pathway nor a paper names the middle compound'.
- #56 **b6** | Pyridoxine 5'-phosphate + Oxygen -> Pyridoxal 5'-phosphate + Hydrogen peroxide | **(c)** run r8 possible: same `lookup/kegg_split.py` rule (R00278).
- #57 **omega3** | Stearidonic acid -> Cis-8,11,14,17-Eicosatetraenoic acid | **(a)** Paper does not state the elongation; no KEGG module/map found for the row (backbone empty).
- #58 **omega3** | Cis-8,11,14,17-Eicosatetraenoic acid -> Eicosapentaenoic acid | **(d)** Run r10 stated 'ETA -> EPA' (D5D). Run's ETA is ChEBI:166893 / PW_C000096, gold's is the cis-8,11,14,17 isomer CHEBI:71488: same compound, different id.
- #59 **omega3** | Eicosapentaenoic acid -> Docosapentaenoic acid (22n-3) | **(a)** Paper does not name docosapentaenoic acid; nothing fetched.
- #60 **omega3** | Docosapentaenoic acid (22n-3) -> Tetracosapentaenoic acid (24:5n-3) | **(a)** Elongation to 24:5n-3 not stated (the paper states only the desaturation).
- #61 **omega3** | Tetracosapentaenoic acid (24:5n-3) -> Tetracosahexaenoic acid | **(d)** Run r5 stated 'tetracosapentaenoic acid (24:5 n-3) -> tetracosahexaenoic acid (24:6 n-3)' is the step; gold name 'Tetracosahexaenoic acid' lacks the '(24:6 n-3)' suffix.
- #62 **omega3** | γ-Linolenic acid -> 8,11,14-Eicosatrienoic acid | **(a)** Paper lists GLA and DGLA in one sentence, states no elongation step; raw LLM output has none.
- #63 **omega3** | Arachidonic acid -> Adrenic acid | **(a)** Adrenic acid not in paper.
- #64 **omega3** | Adrenic acid -> Tetracosatetraenoic acid (24:4n-6) | **(a)** Elongation not stated.
- #65 **omega3** | PC(18:3(9Z,12Z,15Z)/18:2(9Z,12Z)) -> α-Linolenic acid + Linoleic acid | **(a)** R07859 phospholipase A2 never fetched (omega3 row has no KEGG map); paper names ALA/LA only.
- #66 **kdo** | D-Arabinose 5-phosphate -> D-arabinofuranose 5-phosphate | **(d)** Gold step is a ring-form relabel (D-arabinose 5-P -> D-arabinofuranose 5-P) with no enzyme and no KEGG reaction.
- #67 **plastoquinol** | Geranylgeranyl-PP + Isopentenyl pyrophosphate -> Solanesyl-PP + Pyrophosphate | **(a)** KEGG R08752 never fetched. Run has near neighbours r7 (GPP + IPP -> solanesyl-PP, R09250) and r8 (octaprenyl-PP + IPP), both possible.
- #68 **phaseic** | Violaxanthin -> Neoxanthin | **(a)** Phaseic row has no KEGG map (name); abstract only (1,050 chars).
- #69 **phaseic** | Neoxanthin -> 9'-cis-neoxanthin | **(a)** As above.
- #70 **phaseic** | 9'-cis-neoxanthin + Oxygen -> xanthoxin + C25-allenic-apo-aldehyde | **(a)** As above.
- #71 **phaseic** | xanthoxin + NAD -> NADH + Hydrogen Ion + abscisic aldehyde | **(a)** As above.
- #72 **phaseic** | abscisic aldehyde + Water + Oxygen -> (S)-Abscisic acid + Hydrogen peroxide + Hydrogen Ion | **(a)** As above.
- #73 **phaseic** | 8'-hydroxyabscisate -> phaseic acid | **(c)** run r3 possible (agent, R07576): `llm/agent_ground.py ground/check_id` organism rule 'no EC number is known for it'.
- #74 **phaseic** | phaseic acid + reduced electron acceptor -> Dihydrophaseic acid + oxidized electron acceptor | **(b)** R07577 was in the agent's KEGG results (agent ids) but never proposed as a step; EC-less, so `llm/agent_ground.py` would have held it possible.
- #75 **pantothenate** | Pantothenic acid + Adenosine triphosphate -> D-4'-Phosphopantothenate + Adenosine diphosphate | **(c)** run r10 possible (R03018, hsa 53354/79646/80025). `lookup/kegg_promote.py promote` not_chained; by-name run has no stated step at all, so no bridge can exist.
- #76 **pantothenate** | Dephospho-CoA + Adenosine triphosphate -> Coenzyme A + Adenosine diphosphate | **(d)** Run r1 filled merges R00130 (ATP) and R12608 (GTP): outputs ADP + CoA + GDP. score.py CURRENCY has no GDP, so the output side is read as {GDP} and misses gold {CoA, ADP}.
- #77 **pantothenate** | Dephospho-CoA + Water -> Pantetheine 4'-phosphate + Adenosine monophosphate | **(c)** run r12 possible (R03036, hsa 5167/5169). `lookup/kegg_promote.py promote` not_chained.
- #78 **ketone** | Acetoacetic acid -> Acetone + Carbon dioxide | **(c)** run r18 possible: `lookup/kegg.py _frame` module rule, 'hsa has no gene for it, so it is only possible' (EC 4.1.1.4; the decarboxylation is spontaneous).
- #79 **phytanic** | Phytanic acid + Adenosine triphosphate + Coenzyme A -> Phytanoyl-CoA + Adenosine diphosphate + Pyrophosphate | **(c)** run r1 possible (agent, R03631): `llm/agent_ground.py ground/check_id` organism ('hsa has no gene for EC 6.2.1.24').
- #80 **phytanic** | 2-Hydroxyphytanoyl-CoA -> Pristanal + Formyl-CoA | **(a)** By-name run, no paper, no KEGG map; agent used 20 calls, 14 repeats.
- #81 **phytanic** | Pristanal + NAD + Water -> Pristanic acid + NADH | **(a)** As above.
- #82 **sulfate** | Sulfate + Adenosine triphosphate -> Adenosine phosphosulfate + Pyrophosphate | **(b)** RHEA:18133 (sulfate + ATP + H+ = APS + PPi) was in the agent's Rhea reply to query 'sulfate' (twice), never proposed; also KEGG R00529 (hsa gene) not fetched.
- #83 **sulfate** | Adenosine phosphosulfate + Adenosine triphosphate -> Phosphoadenosine phosphosulfate + Adenosine diphosphate | **(a)** APS kinase: not in any reply the agent saw.
- #84 **sulfate** | Phosphoadenosine phosphosulfate + Water -> Adenosine phosphosulfate + Phosphate | **(a)** As above.
- #85 **sulfate** | Phosphoadenosine phosphosulfate + Phenol -> Adenosine 3',5'-diphosphate + Phenol sulphate | **(a)** Phenol sulfotransferase step: not fetched.
- #86 **sulfate** | Phosphoadenosine phosphosulfate + Propyl alcohol -> Adenosine 3',5'-diphosphate + Propyl sulfate | **(a)** PathBank-only propanol sulfation; not fetched.
- #87 **sulfate** | Phosphoadenosine phosphosulfate + Chondroitin -> Adenosine 3',5'-diphosphate + Chondroitin 4-sulfate | **(a)** R02180 not fetched (Rhea replies list heparan sulfate transferases only).
- #88 **sulfate** | Estrone + Phosphoadenosine phosphosulfate -> Estrone sulfate + Adenosine 3',5'-diphosphate | **(a)** R02350 not fetched.
- #89 **pterin** | Dihydroneopterin triphosphate + Water -> Dihydroneopterin phosphate + Pyrophosphate + Hydrogen Ion | **(c)** run r18 possible (agent, RHEA:25302): `llm/agent_ground.py ground/check_id` organism ('ath has no gene for EC 3.6.1.67').
- #90 **pterin** | Dihydroneopterin phosphate + Water -> 7,8-Dihydroneopterin + Phosphate | **(b)** RHEA:25306 (DHN + Pi = DHNP + H2O) was in the agent's Rhea replies (8 times), never proposed; the agent repeated one query 9 times.
- #91 **pterin** | HMDHP + Adenosine triphosphate -> HMDHP pyrophosphate + Adenosine monophosphate + Hydrogen Ion | **(a)** R03503 not fetched.
- #92 **pterin** | 7,8-Dihydroneopterin -> HMDHP + Glycolaldehyde | **(a)** R03504 not fetched (Rhea 52772 is the triphosphate).
- #93 **pterin** | 7,8-Dihydroneopterin -> 7,8-dihydromonapterin | **(a)** R11073 not fetched.
- #94 **pterin** | 7,8-dihydromonapterin -> Glycolaldehyde + HMDHP | **(a)** Bacterial monapterin route; no KEGG reaction.
- #95 **farnesene** | Isopentenyl pyrophosphate -> Dimethylallylpyrophosphate | **(a)** R01123 not fetched (agent asked 'farnesyl diphosphate' only; PlantCyc gave 3 steps).
- #96 **farnesene** | Dimethylallylpyrophosphate + Isopentenyl pyrophosphate -> Geranyl-PP + Pyrophosphate | **(a)** R01658 not fetched.
- #97 **galactose** | Glucose 1-phosphate -> Glucose 6-phosphate | **(d)** Run r24 filled 'D-Glucose 1-phosphate -> alpha-D-Glucose 6-phosphate' (R00959); gold's 'Glucose 6-phosphate' has no anomer mark.
- #98 **epoxysqualene** | Isopentenyl pyrophosphate -> Dimethylallylpyrophosphate | **(c)** run r6 possible: agent step with a tool-returned id R01123, `llm/agent_ground.py ground/check_id` ground() returns possible when the model wrote certainty 'possible' ('it calls it possible'), no failed check; `lookup/kegg_promote.py promote` not_chained.
- #99 **epoxysqualene** | Dimethylallylpyrophosphate + Isopentenyl pyrophosphate -> Geranyl-PP + Pyrophosphate | **(c)** run r5 possible (R01658): same `llm/agent_ground.py ground/check_id` certainty rule; `lookup/kegg_promote.py promote` not_chained.
- #100 **epoxysqualene** | Farnesyl pyrophosphate + NADH + Hydrogen Ion -> Squalene + NAD + Pyrophosphate | **(a)** R06223 not fetched (agent KEGG replies held R02003, R01658, R01123 only).
- #101 **phylloquinol** | Geranylgeranyl-PP + NADPH + Hydrogen Ion -> dihydrogeranylgeranyl diphosphate + NADP | **(a)** R08754 not in any reply; agent proposed the lump R02063 (GGPP + 3 NADPH -> phytyl-PP) as run r13, held possible by the model's certainty.
- #102 **phylloquinol** | dihydrogeranylgeranyl diphosphate + NADPH + Hydrogen Ion -> tetrahydrogeranylgeranyl diphosphate + NADP | **(a)** R08755 not in any reply; same lump r13.
- #103 **phylloquinol** | tetrahydrogeranylgeranyl diphosphate + NADPH + Hydrogen Ion -> Phytyl diphosphate + NADP | **(b)** R08756 was in the agent's first KEGG reply; the model proposed the lump R02063 instead.

## 3. Extras: wrong vs real

300 extras (`C:/t/slimfetch/j37/extras.py` replicates score.py; per-step table with id, status, equation, sources, gene flag and quote is `C:/t/slimfetch/j37/extras.tsv`). Verdict letters: **R** right in substance (duplicate, lumped or alternate form of a gold step the scorer did not match); **O** real and in the pathway, omitted from the PathBank gold; **X** real chemistry but a different pathway or process; **W** wrong (wrong reaction, direction, organism, compound, or not a reaction). Real, not in PathBank = R + O + X. Wrong = W.

Rows from JOB34_CORRECTNESS.md are reused as is (its "WRONG" includes X-type steps, so JOB34 wrong counts are an upper bound): shikimate 41 = 1 right / 5 real-omitted / 35 wrong; galactose 29 = 2 / 8 / 19; folate 22 = 0 / 16 / 6; cysteine 20 = 0 / 11 / 8, 1 awaiting a ruling. Same step ids as final33.

**Totals: 300 extras = 200 real but not in PathBank (R 21, O 134, X 45; JOB34 rows counted as R/O only), 99 wrong, 1 awaiting a ruling.** So about two thirds of the extras are real chemistry and the extras number mostly measures gold incompleteness.

| row | extras | R | O | X | W | source for the verdicts |
|---|---|---|---|---|---|---|
| shikimate (JOB34) | 41 | 1 | 5 | | 35 | JOB34_CORRECTNESS.md |
| galactose (JOB34) | 29 | 2 | 8 | | 19 | JOB34_CORRECTNESS.md |
| folate (JOB34) | 22 | 0 | 16 | | 6 | JOB34_CORRECTNESS.md |
| cysteine (JOB34) | 20 | 0 | 11 | | 8 (+1 awaiting) | JOB34_CORRECTNESS.md |
| ketone | 17 | 6 | 3 | 5 | 3 | W: r10 acetyl-CoA -> ATP is not a reaction; r11, r15 fail the KEGG gene note. X: cholesterol/mevalonate side branches |
| thiamine | 17 | 0 | 3 | 10 | 4 | O: r6, r13, r19 (KEGG map00730, hsa gene). X: r1-r4, r21-r25, r49, r58 PRPP/purine/glycolysis from other maps. W: r5, r14, r15, r23 bacterial ThiS/ThiG chemistry, no human gene |
| carotenoid | 19 | 0 | 10 | 1 | 8 | O: r1-r4, r10, r11, r17-r19, r47 (map00906, ath genes). X: r5 squalene. W: r32-r37 substrates not in Arabidopsis (KEGG gene note), r49 torulene (fungal), r82 FPS written in reverse |
| glutathione | 15 | 0 | 8 | 7 | 0 | O: r4, r5, r7, r18, r35-r37, r73 (map00480, hsa genes). X: r12-r17 methionine cycle and transsulfuration, r78 SHMT |
| omega3 | 14 | 4 | 4 | 2 | 4 | R: r5, r10, r18, r19 are gold steps the scorer missed (bucket d). W: r11, r12 absent in humans, r13 vague, r15 NADH -> NAD |
| aba | 10 | 1 | 9 | | 0 | r14 duplicates r13; others map00906 with ath genes |
| histamine | 9 | 1 | 5 | 1 | 2 | O: r1-r5 protein histidine methylation (paper-stated). W: r8 microbial enzyme, r13 R00069 (wrong substrate; KEGG definition checked) |
| carnitine | 9 | 0 | 2 | 1 | 6 | W: r7-r12 are BBOX1 mechanism intermediates, not separate reactions |
| pterin | 9 | 0 | 0 | 8 | 1 | X: Moco and DHFS steps (other maps). W: r16 tungsten cofactor |
| spermidine | 8 | 1 | 5 | 2 | 0 | r2 is gold step #4 (bucket d); r5-r9 map00270 hsa genes; r10, r11 hypusination is protein modification |
| phylloquinol | 8 | 0 | 8 | | 0 | map00130 with ath genes |
| urea | 7 | 0 | 5 | 1 | 1 | W: r11 bacterial N-acetylglutamate route. X: r2 NOS |
| choline | 7 | 0 | 7 | | 0 | map00564 / Reactome |
| heme | 6 | 1 | 3 | 1 | 1 | W: r23 R02480 is cytochrome c -> apocytochrome c + heme (KEGG definition). X: r62 GDH |
| b6 | 6 | 0 | 6 | | 0 | map00750 |
| kdo | 5 | 1 | | 4 | 0 | X: GDP-fucose route |
| taurine | 4 | 0 | 4 | | 0 | R01686, R03720, R02973 (pantetheinase), R02794 (map00430, hsa genes) |
| catecholamine | 4 | 0 | 2 | 2 | 0 | map00350 |
| creatine | 3 | 1 | 2 | | 0 | |
| sulfate | 3 | 0 | 3 | | 0 | Reactome sulfation steps not in gold |
| gibberellin | 2 | 0 | 2 | | 0 | |
| plastoquinol | 2 | 1 | 1 | | 0 | |
| pantothenate | 2 | 1 | | | 1 | W: r33 cites R02973 (pantetheinase) for a pantothenate + Cys ligase step; `check_id` accepted it |
| epoxysqualene | 2 | 0 | 2 | | 0 | |
| farnesene, phaseic, phytanic, caffeine | 0 | | | | | |

The wrong extras come from four mechanisms: (1) the KEGG map frame lets in reactions of other organisms (shikimate, galactose, carotenoid W); (2) one enzyme mechanism split into several steps (carnitine BBOX1, 6); (3) an agent step whose cited id does not match its equation (pantothenate r33); (4) KEGG's written direction kept even when reversed (carotenoid r82, heme r23).

## 4. The 3 changes that raise found most for the fewest extras

Measured with `C:/t/slimfetch/j37/sim.py` and `sim2.py`: a no-network replay of the 32 saved `pathway.json` files that flips the affected `possible` steps to `filled` and rescores with the real `tests/set/score.py`. The baseline replay reproduces 188 found, 300 extras exactly. These are upper bounds: each real change must be checked for correctness before merge.

### Change 1: honor a verified database id over the model's "possible" (agent grounding)

- Gate: `slim/t2pw_slim/llm/agent_ground.py` `ground()`: `if st.certainty == "possible" or not (stated or filled)` returns possible, even when a tool returned the id and `check_id` passed. 17 agent steps over the 32 runs are in this state.
- Change: when `check_id` passes (id returned by a tool, organism gene present), set filled whatever the model said. In the same change, tighten `check_id` so the result line must hold the step's substrate and product, not just one compound; today that is how pantothenate r33 passed on R02973. Without the tightening this change adds bad steps.
- Expected: **+4 found, +1 extra** (b6 +1/0, plastoquinol +1/0, epoxysqualene +2/0, histamine 0/+1). Misses it fixes: #67 (plastoquinol), #98, #99 (epoxysqualene), one of #55/#56 (b6).
- Extras cost per row: histamine +1, all others 0.
- Files: `slim/t2pw_slim/llm/agent_ground.py`; plus `slim/t2pw_slim/llm/agent.py` to drop repeated calls and resolve a KEGG pathway name (30% of the 354 agent calls are repeats and 30% return empty: hsa00190 asked 8 times for urea, hsa00220 for heme, one Rhea query 9 times for pterin).
- Job 35 or 36? Job 35 adds an organism check on quoted steps (quote path); this is the model-certainty path. **Not covered by either.**

### Change 2: let `kegg_promote` accept a gene-backed KEGG step that touches a solid step

- Gate: `slim/t2pw_slim/lookup/kegg_promote.py` `promote`: only a bridge between two STATED steps; `_plain()` drops any step with a paper quote or agent evidence; a by-name run has no stated steps at all. 14 of the 34 (c) misses end in `not_chained`.
- Change: promote a possible, gene-backed step in KEGG's written direction when one side chains to a solid step (stated or filled) and the other side is not a currency.
- Expected: one-side rule **+11 found, +20 extras** (heme +2/+1, histamine +2/0, folate +2/+7, cysteine 0/+9, pantothenate +2/0, plastoquinol +1/0, epoxysqualene +2/0, taurine 0/+1, glutathione 0/+1, galactose 0/+1). Stricter rule (both sides touch a solid step): **+3 found, +9 extras** (pantothenate +2/0, histamine +1/0, heme 0/+1, taurine 0/+1, folate 0/+4, cysteine 0/+2, galactose 0/+1).
- Recommendation: use the one-side rule only for runs with no paper (the by-name rows: pantothenate, epoxysqualene, taurine, plastoquinol, histamine, heme), about +9 found for +2 extras in the replay; keep folate and cysteine on the stricter rule since they carry +7 and +9 extras.
- Files: `slim/t2pw_slim/lookup/kegg_promote.py` (adjacency test may also touch `slim/t2pw_slim/lookup/kegg_map.py`).
- Job 35 or 36? Job 36 touches the same file only to unhold R02287 and R00220 (`HELD`). The 14 not_chained cases are **not covered**; do it after job 36 to avoid a conflict.

### Change 3: EC-less KEGG reactions next to a solid step

- Gate: `slim/t2pw_slim/lookup/kegg_promote.py` `no_gene` and `slim/t2pw_slim/lookup/kegg.py` `_frame` (`ok` needs an organism gene via EC; only the first MAP_CAP=25 other reactions are taken). 11 (c) misses and 5 (b) misses (carotenoid R07576, R07577; heme R04973, R04971; cysteine R04861) are EC-less.
- Change: a KEGG reaction with no EC but a named equation that chains to a solid step becomes filled with a note "no EC known"; raise MAP_CAP for reactions touching the chain.
- Expected: **+5 found, +8 extras** (carotenoid +2/+2, heme +2/0, b6 +1/+1, histamine 0/+2, taurine 0/+1, caffeine 0/+1, pantothenate 0/+1). The both-sides form gives 0 gain.
- Job 35 or 36? **Covered by job 36** (reactions with no EC, steps from other maps). Do not build it separately; use +5 found / +8 extras as job 36's target.

### Combined, and what no change fixes

C1+C2+C3 together in the replay: **205 found (+17), 329 extras (+29)**. Alone: 192 / 199 / 193 found. Not already in job 35 or 36: Changes 1 and 2, about +15 found for +21 extras (one-side rule), or +7 found for +10 extras with the stricter rule.

Not fixable by these:
- **(a) 46 steps were never fetched**, the largest block. Rows with no KEGG map and only an abstract (phaseic, omega3, pterin, sulfate, phytanic, farnesene) hold about 25 of them. The fix is upstream: full-text fetching, and the agent resolving a pathway name to a KEGG map (the named must-fix in slim/ERRORS.md).
- **(d) 15 are scorer or gold issues**, not pipeline gaps: CURRENCY lacks GDP/GTP (pantothenate #76), anomer marks (galactose #97), isomer and name suffixes (omega3 #58, #61; carotenoid #6), unexpanded dcAdoMet (spermidine #4), gold direction (histamine #21, folate #40, #43, #48). Fixing score.py or the gold files would raise found by up to 15 with 0 extras but is not a pipeline gain and should not be counted as one.
- Side bug worth a ticket: the agent step parser fuses reagents into one compound ("Theophylline + NADH + H+ + Oxygen") in 7 caffeine reactions (r25-r31; `C:/t/slimfetch/j37/plusnames.py`), which makes those steps ungroundable (#1).
