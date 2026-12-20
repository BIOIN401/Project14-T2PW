# Gold fixes (job 42)

Each change below was checked against KEGG (rest.kegg.jp, 2026-12-20), Rhea, or the pathway's own chain before it was made. A gold
step was not changed to make a run match it. Files are CRLF with `ensure_ascii` JSON, as before.

## Changed

| Gold file | Change | Why | Source |
|---|---|---|---|
| `PW123846` (carotenoid) step 33 | Split in two: 9-cis-violaxanthin + O2 -> xanthoxin + C25-epoxy-apo-aldehyde (NCED), then xanthoxin + NAD -> abscisic aldehyde + NADH (xanthoxin dehydrogenase, ABA2) | The step named only the second enzyme (xanthoxin dehydrogenase) but listed the first substrate; xanthoxin, the product of the first reaction and substrate of the second, was missing. Ids added: xanthoxin CHEBI:32304 / C13453, C25-epoxy-apo-aldehyde CHEBI:34597 / C14045, 9-cis-violaxanthin CHEBI:35305 / C13433 (from KEGG DBLINKS). No PathWhiz id was invented | KEGG R06953 (C13433 + O2 <=> C13453 + C14045), R06954 (C13453 + NAD+ <=> C13455 + NADH + H+); EC 1.13.11.51, EC 1.1.1.288 |
| `PW123846` (carotenoid) step 40 (now 41) | Reversed: ABA glucose ester + water -> abscisic acid + glucose (+ H+) | The enzyme is the beta-glucosidase; gold had the glucose ester being formed from free glucose, which that enzyme does not do (ABA-GE is made from UDP-glucose, R07575) | KEGG R09723 (ABA-GE + H2O <=> D-glucose + abscisate), EC 3.2.1.175 |
| `PW012919` (kdo) step 1 | Removed (D-arabinose 5-phosphate -> D-arabinofuranose 5-phosphate, no enzyme). Step 2 now takes D-arabinose 5-phosphate (ids of the removed step's input) | A ring-closure drawn as a step, with no enzyme. KEGG's KdsA reaction takes D-arabinose 5-phosphate directly, and Rhea has no reaction for the furanose form | KEGG R03254 |
| `PW000038` (taurine) step 4 | Merged into step 3 (3-sulfinoalanine -> hypotaurine + CO2); glutamate decarboxylase 1 added to step 3's enzymes | Same equation as step 3 (cysteine sulfinic acid decarboxylase): one chemical step counted twice | KEGG R02466 (EC 4.1.1.15 and 4.1.1.29) |
| `PW000038` (taurine) step 7 | Merged into step 6 (cysteic acid -> taurine + CO2); glutamate decarboxylase 1 added to step 6's enzymes | Same equation as step 6 | KEGG R01682 (EC 4.1.1.15 and 4.1.1.29), Rhea 25221 |
| `PW000043` (histamine) step 17 | Merged into step 16; its enzyme (histidine--tRNA ligase, cytoplasmic) is added to step 16's enzymes | Same equation as step 16 (mitochondrial isoenzyme): one chemical step counted twice | same reaction, KEGG R03655 / EC 6.1.1.21 |

Effect on the 32 saved final36 runs, scorer unchanged (old scorer): 187/292 -> 188/289 found, extras 259 -> 256.

## Checked and left alone

| Candidate | Finding |
|---|---|
| folate steps 0 and 1 (dihydrofolate reductase, "written backwards") | Both are written exactly as KEGG R00939 / EC 1.5.1.3 write them (THF + NADP+ <=> DHF + NADPH + H+; R02235 for folate). The cell runs the reaction the other way, but both databases list this direction, so it is not an error of the gold. This is the S3 question below |
| histamine step 9 (urocanate hydratase, IP -> urocanate + water) | Written as KEGG R02914, EC 4.2.1.49 and Rhea 13101 write it (4-imidazolone-5-propanoate = urocanate + H2O). Same S3 question |
| folate steps 7 and 13 ("duplicate") | Not a duplicate. Step 7 is NADPH (EC 1.5.1.5, R01220), step 13 is NADH (EC 1.5.1.15, R01218). The scorer ignores NAD(P)H, so they look alike to it. Left as two steps |
| reversed pairs: pantothenate 6/8, thiamine 2/3, B6 6/7, folate 11/12, histamine 0/1 and 14/15 | Two directions of one reversible reaction, each with its own enzyme in PathBank. Left alone |

## Not applied, measured (new scorer + new gold = 193 found / 251 extras)

| Option | Found | Extras | What it adds |
|---|---|---|---|
| S3: accept a reverse step when its cofactors are mirrored | 195 (+2) | 249 (-2) | histamine step 9 (urocanate hydratase), folate step 1 (DHFR) |
| S5: one run step for 2 or 3 gold steps (private intermediates) | 198 (+5) | 245 (-6) | epoxysqualene steps 0 and 1 (IPP -> DMAPP -> GPP), phylloquinol steps 0 to 2 (GGPP -> phytyl-PP in three reductions) |
| S3 + S5 | 200 (+7) | 243 (-8) | both |

The product owner has not ruled on S3 or S5. Both change what counts as found.
