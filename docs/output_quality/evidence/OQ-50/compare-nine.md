# Kit comparison: A=oq50-base9 -> B=oq50-head9d

oq50-base9: tree: C:/t/oq/OQ-50-base | sha: 4e3f98dbdea7a543ec6a04d548ce93d49849fe95
oq50-head9d: tree: C:/t/oq/OQ-50 | sha: d5d0722561a916d77a76e1e2654e75bba1f66fc3

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| ceramide-sphingolipid | differs | 30 -> 10 | 6 -> 6 | 23 | 2 |
| chlorophyll | differs | 74 -> 39 | 16 -> 16 | 36 | 0 |
| coenzyme-a | differs | 11 -> 9 | 8 -> 8 | 3 | 0 |
| ent-item6 | differs | 14 -> 10 | 3 -> 3 | 5 | 0 |
| enterobactin | differs | 16 -> 11 | 3 -> 3 | 6 | 0 |
| furochromone | differs | 68 -> 8 | 2 -> 2 | 61 | 1 |
| lipid-a | differs | 24 -> 9 | 12 -> 12 | 16 | 0 |
| menaquinone | differs | 16 -> 13 | 3 -> 3 | 4 | 0 |
| sour-taste | differs | 2 -> 2 | 5 -> 5 | 3 | 2 |

## ceramide-sphingolipid

Counts per check that moved: drawing_vs_sbml error 16 -> 0; invariants:place_gap error 4 -> 2; invariants:sbml_layout info 1 -> 0; names error 2 -> 0

Only in A (gone in B) (23):
- [error] drawing_vs_sbml: R10 (payload 9): substrate 'sphingomyelin': the drawing places it in 'endoplasmic reticulum', the SBML (r_10) in 'Golgi apparatus'
- [error] drawing_vs_sbml: R13 (payload 12): catalyst 'ceramidase': the drawing places it in 'endoplasmic reticulum', the SBML (r_13) in 'unspecified location'
- [error] drawing_vs_sbml: R13 (payload 12): product 'fatty acid': the drawing places it in 'endoplasmic reticulum', the SBML (r_13) in 'unspecified location'
- [error] drawing_vs_sbml: R14 (payload 13): catalyst 'sphingomyelinase': the drawing places it in 'endoplasmic reticulum', the SBML (r_14) in 'unspecified location'
- [error] drawing_vs_sbml: R14 (payload 13): product 'phosphorylcholine': the drawing places it in 'endoplasmic reticulum', the SBML (r_14) in 'unspecified location'
- [error] drawing_vs_sbml: R14 (payload 13): substrate 'sphingomyelin': the drawing places it in 'endoplasmic reticulum', the SBML (r_14) in 'Golgi apparatus'
- [error] drawing_vs_sbml: R15 (payload 14): catalyst 'S1P phosphatase': the drawing places it in 'endoplasmic reticulum', the SBML (r_15) in 'unspecified location'
- [error] drawing_vs_sbml: R9 (payload 8): catalyst 'sphingosine kinase': the drawing places it in 'endoplasmic reticulum', the SBML (r_9) in 'unspecified location'
- [error] drawing_vs_sbml: molecule L-serine: one drawn molecule in one place is 2 SBML species: 'L-serine' in 'endoplasmic reticulum', 'serine' in 'endoplasmic reticulum'
- [error] drawing_vs_sbml: molecule S1P phosphatase: the drawing shows it in 'endoplasmic reticulum'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule ceramidase: the drawing shows it in 'endoplasmic reticulum'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule fatty acid: the drawing shows it in 'endoplasmic reticulum'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule phosphorylcholine: the drawing shows it in 'endoplasmic reticulum' and 'medial Golgi'; the SBML has 2 species of it, in 'medial Golgi' and 'unspecified location'
- [error] drawing_vs_sbml: molecule sphingomyelin: the drawing shows it in 'Golgi apparatus' and 'endoplasmic reticulum' and 'medial Golgi'; the SBML has 2 species of it, in 'Golgi apparatus' and 'medial Golgi'
- [error] drawing_vs_sbml: molecule sphingomyelinase: the drawing shows it in 'endoplasmic reticulum'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule sphingosine kinase: the drawing shows it in 'endoplasmic reticulum'; the SBML has 1 species of it, in 'unspecified location'
- [error] invariants:duplicate_step: reactions: #0 'SPT reaction', #3 'serine palmitoyltransferase reaction' are the same substrates and products in the same place (endoplasmic reticulum): L-serine + palmitoyl-CoA -> 3-Dehydrosphinganine
- [error] invariants:place_gap: molecule ceramide: used in 'medial Golgi' but made only in 'endoplasmic reticulum' and 'lysosome', and no transport brings it
- [error] invariants:place_gap: molecule phosphorylcholine: used in 'medial Golgi' but made only in 'endoplasmic reticulum', and no transport brings it
- [error] invariants:place_gap: molecule sphingomyelin: used in 'endoplasmic reticulum' but made only in 'Golgi apparatus' and 'medial Golgi', and no transport brings it
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cell, c_plasma_membrane
- [error] names: compound row 1: displayed name '3-Dehydrosphinganine' is a database name, not the paper's name '3-ketodihydrosphingosine', and not a name or synonym its mapped record carries ('3-DHPG', '3-ketodihydrosphingosine')
- [error] names: compound row 2: displayed name 'Sphinganine' is a database name, not the paper's name 'dihydrosphingosine', and not a name or synonym its mapped record carries ('d18:0', 'dihydrosphingosine')

Only in B (new) (2):
- [error] invariants:duplicate_step: reactions: #0 'SPT reaction', #3 'serine palmitoyltransferase reaction' are the same substrates and products in the same place (endoplasmic reticulum): L-serine + palmitoyl-CoA -> 3-ketodihydrosphingosine
- [error] invariants:place_gap: molecule ceramide: used in 'medial Golgi' but made only in 'Golgi apparatus' and 'endoplasmic reticulum' and 'lysosome', and no transport brings it

drawing.json moved (18): styles.auto.H: 1152 -> 1336; styles.auto.W: 2107 -> 2536; styles.auto.backward_products: 3 -> 2; styles.auto.crossings: 2 -> 1; styles.auto.duplicate_names: 7 -> 8; styles.bands.H: 1152 -> 1336; styles.bands.W: 2107 -> 2536; styles.bands.backward_products: 3 -> 2; styles.bands.crossings: 2 -> 1; styles.bands.duplicate_names: 7 -> 8; styles.cell.H: 854 -> 1056; styles.cell.W: 3933 -> 3318; styles.cell.backward_products: 3 -> 2; styles.cell.duplicate_names: 7 -> 8; styles.spine.H: 956 -> 800; styles.spine.W: 1218 -> 1376; styles.spine.backward_products: 1 -> 2; styles.spine.duplicate_names: 7 -> 8


## chlorophyll

Counts per check that moved: drawing_vs_sbml error 35 -> 0; invariants:sbml_layout info 1 -> 0

Only in A (gone in B) (36):
- [error] drawing_vs_sbml: R19 (payload 18): regulator 'GUN4' is a regulator in the SBML (r_19) but absent in the drawing
- [error] drawing_vs_sbml: R20 (payload 19): regulator 'FC1' is a regulator in the SBML (r_20) but absent in the drawing
- [error] drawing_vs_sbml: R20 (payload 19): regulator 'glutamyl-tRNA reductase' is a regulator in the SBML (r_20) but absent in the drawing
- [error] drawing_vs_sbml: molecule ABI4: drawn in 'plastid' but has no SBML species
- [error] drawing_vs_sbml: molecule ALAD1/HEMB1: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule ALAD1/HEMB1 promoter: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule ARR10: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule ARR12: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule CCA1: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule CHL27: drawn in 'thylakoid membrane' but has no SBML species
- [error] drawing_vs_sbml: molecule CHLD: drawn in 'thylakoid membrane' but has no SBML species
- [error] drawing_vs_sbml: molecule CHLH promoter: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule CHLI2: drawn in 'thylakoid membrane' but has no SBML species
- [error] drawing_vs_sbml: molecule COP1: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule CRY1: drawn in 'plastid' but has no SBML species
- [error] drawing_vs_sbml: molecule EIN3: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule FHY3: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule GUN1: drawn in 'plastid' but has no SBML species
- [error] drawing_vs_sbml: molecule GUN4: the drawing shows it once, in 'thylakoid membrane'; the SBML has 2 species: 'GUN4' in 'plastid', 'GUN4' in 'thylakoid membrane'
- [error] drawing_vs_sbml: molecule GluTR1: drawn in 'plastid' but has no SBML species
- [error] drawing_vs_sbml: molecule HDA15: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule HEMA1 promoter: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule HY5: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule LHCB1.1: drawn in 'plastid' but has no SBML species
- [error] drawing_vs_sbml: molecule LHY: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule PIF3: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule PORA promoter: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule PORB promoter: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule PORC promoter: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule PhANGs: drawn in 'plastid' but has no SBML species
- [error] drawing_vs_sbml: molecule RBCS: drawn in 'plastid' but has no SBML species
- [error] drawing_vs_sbml: molecule RVE1: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule SCL27: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule TOC1: drawn in 'nucleus' but has no SBML species
- [error] drawing_vs_sbml: molecule miR171c: drawn in 'nucleus' but has no SBML species
- [info] invariants:sbml_layout: sbml compartments: 5 compartments without a layout glyph: c_cell, c_chloroplast, c_cytosol, c_endoplasmic_reticulum, c_stroma

drawing.json moved (9): styles.auto.H: 1922 -> 1656; styles.auto.W: 2298 -> 2264; styles.auto.node_overlaps: 0 -> 1; styles.bands.H: 1922 -> 1656; styles.bands.W: 2298 -> 2264; styles.bands.node_overlaps: 0 -> 1; styles.cell.H: 1236 -> 1096; styles.cell.W: 5838 -> 5105; styles.spine.W: 2257 -> 2211


## coenzyme-a

Counts per check that moved: drawing_vs_sbml error 2 -> 0; invariants:sbml_layout info 1 -> 0

Only in A (gone in B) (3):
- [error] drawing_vs_sbml: molecule CymR: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule CysK: drawn in 'cytoplasm' but has no SBML species
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cell, c_plasma_membrane

drawing.json moved (3): styles.bands.W: 2157 -> 2120; styles.cell.W: 2218 -> 2168; styles.cell.crossings: 10 -> 9


## ent-item6

Counts per check that moved: drawing_vs_sbml error 3 -> 0; invariants:sbml_layout info 1 -> 0; names error 1 -> 0

Only in A (gone in B) (5):
- [error] drawing_vs_sbml: molecule EntB: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule Fur: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule promoters of three ent gene clusters: drawn in 'cytoplasm' but has no SBML species
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_cell
- [error] names: compound row 7: displayed name 'Pyruvic acid' is a database name, not the paper's name 'pyruvate', and not a name or synonym its mapped record carries ('Pyruvate', 'pyruvate')

drawing.json moved (12): styles.auto.H: 876 -> 804; styles.auto.W: 1739 -> 1697; styles.auto.crossings: 6 -> 2; styles.bands.H: 876 -> 804; styles.bands.W: 1739 -> 1697; styles.bands.crossings: 6 -> 2; styles.cell.H: 996 -> 924; styles.cell.W: 2046 -> 1844; styles.cell.crossings: 4 -> 2; styles.spine.H: 954 -> 868; styles.spine.W: 1931 -> 1909; styles.spine.crossings: 5 -> 3


## enterobactin

Counts per check that moved: drawing_vs_sbml error 4 -> 0; invariants:sbml_layout info 1 -> 0; names error 1 -> 0

Only in A (gone in B) (6):
- [error] drawing_vs_sbml: molecule EntB: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule EntC: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule Fur: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule ent gene clusters: drawn in 'cytoplasm' but has no SBML species
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_cell
- [error] names: compound row 4: displayed name 'Pyruvic acid' is a database name, not the paper's name 'pyruvate', and not a name or synonym its mapped record carries ('Pyruvate', 'pyruvate')

drawing.json moved (13): styles.auto.H: 1020 -> 948; styles.auto.W: 1606 -> 1541; styles.auto.crossings: 9 -> 6; styles.auto.node_overlaps: 0 -> 1; styles.bands.H: 1020 -> 948; styles.bands.W: 1606 -> 1541; styles.bands.crossings: 9 -> 6; styles.bands.node_overlaps: 0 -> 1; styles.cell.H: 1140 -> 1068; styles.cell.W: 2181 -> 1734; styles.cell.crossings: 12 -> 8; styles.spine.W: 1900 -> 1803; styles.spine.crossings: 15 -> 6


## furochromone

Counts per check that moved: drawing_vs_sbml error 59 -> 0; names error 1 -> 0

Only in A (gone in B) (61):
- [error] drawing_vs_sbml: R1 (payload 0): catalyst 'SdPCS': the drawing places it in 'cell', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0): product 'noreugenin': the drawing places it in 'cell', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0): substrate 'malonyl-CoA': the drawing places it in 'cell', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R10 (payload 9): catalyst 'SdPT': the drawing places it in 'cell', the SBML (r_10) in 'unspecified location'
- [error] drawing_vs_sbml: R10 (payload 9): product 'peucenin': the drawing places it in 'cell', the SBML (r_10) in 'unspecified location'
- [error] drawing_vs_sbml: R10 (payload 9): substrate 'Dimethylallylpyrophosphate': the drawing places it in 'cell', the SBML (r_10) in 'unspecified location'
- [error] drawing_vs_sbml: R10 (payload 9): substrate 'MgCl2': the drawing places it in 'cell', the SBML (r_10) in 'unspecified location'
- [error] drawing_vs_sbml: R10 (payload 9): substrate 'noreugenin': the drawing places it in 'cell', the SBML (r_10) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): catalyst 'SdPT': the drawing places it in 'cell', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): product 'peucenin': the drawing places it in 'cell', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): substrate 'Dimethylallylpyrophosphate': the drawing places it in 'cell', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): substrate 'noreugenin': the drawing places it in 'cell', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'SdPC': the drawing places it in 'cell', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): product 'visamminol': the drawing places it in 'cell', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): substrate 'peucenin': the drawing places it in 'cell', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R4 (payload 3): catalyst 'SdCH': the drawing places it in 'cell', the SBML (r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R4 (payload 3): product 'norcimifugin': the drawing places it in 'cell', the SBML (r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R4 (payload 3): substrate 'visamminol': the drawing places it in 'cell', the SBML (r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'SdCH': the drawing places it in 'cell', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): product 'cimifugin': the drawing places it in 'cell', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): substrate '5-O-methylvisamminol': the drawing places it in 'cell', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'SdOMT': the drawing places it in 'cell', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): product '5-O-methylvisamminol': the drawing places it in 'cell', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'S-adenosylmethionine': the drawing places it in 'cell', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'visamminol': the drawing places it in 'cell', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'SdOMT': the drawing places it in 'cell', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): product 'cimifugin': the drawing places it in 'cell', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): substrate 'S-adenosylmethionine': the drawing places it in 'cell', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): substrate 'norcimifugin': the drawing places it in 'cell', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'SdUGT1': the drawing places it in 'cell', the SBML (r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'SdUGT2': the drawing places it in 'cell', the SBML (r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R8 (payload 7): product '5-O-methylvisamminoside': the drawing places it in 'cell', the SBML (r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R8 (payload 7): substrate '5-O-methylvisamminol': the drawing places it in 'cell', the SBML (r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R8 (payload 7): substrate 'UDP-Glc': the drawing places it in 'cell', the SBML (r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R9 (payload 8): catalyst 'SdUGT1': the drawing places it in 'cell', the SBML (r_9) in 'unspecified location'
- [error] drawing_vs_sbml: R9 (payload 8): catalyst 'SdUGT2': the drawing places it in 'cell', the SBML (r_9) in 'unspecified location'
- [error] drawing_vs_sbml: R9 (payload 8): product 'prim-O-glucosylcimifugin': the drawing places it in 'cell', the SBML (r_9) in 'unspecified location'
- [error] drawing_vs_sbml: R9 (payload 8): substrate 'UDP-Glc': the drawing places it in 'cell', the SBML (r_9) in 'unspecified location'
- [error] drawing_vs_sbml: R9 (payload 8): substrate 'cimifugin': the drawing places it in 'cell', the SBML (r_9) in 'unspecified location'
- [error] drawing_vs_sbml: molecule 5-O-methylvisamminol: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule 5-O-methylvisamminoside: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule Dimethylallylpyrophosphate: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule MgCl2: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule S-adenosylmethionine: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule SdCH: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule SdOMT: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule SdPC: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule SdPCS: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule SdPT: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule SdUGT1: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule SdUGT2: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule UDP-Glc: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule cimifugin: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule malonyl-CoA: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule norcimifugin: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule noreugenin: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule peucenin: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule prim-O-glucosylcimifugin: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule visamminol: the drawing shows it in 'cell'; the SBML has 1 species of it, in 'unspecified location'
- [warning] invariants:duplicate_step_main: reactions: #1 'SdPT reaction', #9 'SdPT reaction' are the same main substrates and products (cofactors ignored) in the same place (cell): Dimethylallylpyrophosphate + noreugenin -> peucenin
- ... 1 more

Only in B (new) (1):
- [warning] invariants:duplicate_step_main: reactions: #1 'SdPT reaction', #9 'SdPT reaction' are the same main substrates and products (cofactors ignored) in the same place (location not stated): DMAPP + noreugenin -> peucenin

drawing.json moved (9): styles.auto.H: 608 -> 616; styles.auto.W: 1798 -> 1636; styles.auto.crossings: 5 -> 4; styles.auto.style_drawn: bands -> spine; styles.bands.W: 1798 -> 1752; styles.bands.node_overlaps: 0 -> 1; styles.cell.H: 706 -> 630; styles.cell.W: 1991 -> 1854; styles.spine.W: 1691 -> 1636


## lipid-a

Counts per check that moved: drawing_vs_sbml error 14 -> 0; invariants:sbml_layout info 1 -> 0; names error 1 -> 0

Only in A (gone in B) (16):
- [error] drawing_vs_sbml: T4 (payload 3): product 'core-lipid A': the drawing places it in 'periplasmic leaflet of the inner membrane', the SBML (t_4) in 'periplasmic leaflet of inner membrane'
- [error] drawing_vs_sbml: T4 (payload 3): substrate 'core-lipid A': the drawing places it in 'cytoplasmic leaflet of the inner membrane', the SBML (t_4) in 'cytoplasmic leaflet of inner membrane'
- [error] drawing_vs_sbml: T5 (payload 4): substrate 'core-lipid A': the drawing places it in 'periplasmic leaflet of the inner membrane', the SBML (t_5) in 'periplasmic leaflet of inner membrane'
- [error] drawing_vs_sbml: T7 (payload 6): product 'Kdo-lipid A': the drawing places it in 'inner membrane periplasmic leaflet', the SBML (t_7) in 'periplasmic leaflet of inner membrane'
- [error] drawing_vs_sbml: T7 (payload 6): substrate 'Kdo-lipid A': the drawing places it in 'inner membrane cytoplasmic leaflet', the SBML (t_7) in 'cytoplasmic leaflet of inner membrane'
- [error] drawing_vs_sbml: molecule (p)ppGpp: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule 2,3-diacylglucosamine-1-phosphate: one drawn molecule in one place is 2 SBML species: '2,3-diacylglucosamine' in 'cytoplasm', '2,3-diacylglucosamine-1-phosphate' in 'cytoplasm'
- [error] drawing_vs_sbml: molecule FabI: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule GcvB: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule Kdo-lipid A: the drawing shows it in 'cytoplasm' and 'inner membrane' and 'inner membrane cytoplasmic leaflet' and 'inner membrane periplasmic leaflet' and 'membrane'; the SBML has 5 species of it, in 'cytoplasm' and 'cytoplasmic leaflet of in
- [error] drawing_vs_sbml: molecule cardiolipin: drawn in 'inner membrane' but has no SBML species
- [error] drawing_vs_sbml: molecule core-lipid A: the drawing shows it in 'cytoplasmic leaflet of inner membrane' and 'cytoplasmic leaflet of the inner membrane' and 'inner membrane' and 'outer membrane' and 'periplasm' and 'periplasmic leaflet of inner membrane' and 'periplasmic
- [error] drawing_vs_sbml: molecule fatty acyl-CoA synthetase: drawn in 'cytoplasm' but has no SBML species
- [error] drawing_vs_sbml: molecule palmitoyl-CoA: drawn in 'cytoplasm' but has no SBML species
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_cell
- [error] names: compound row 23: displayed name 'Myristic acid' is a database name, not the paper's name 'myristate', and not a name or synonym its mapped record carries ('12-O-Tetradecanoylphorbol 13-acetate', '12-Tetradecanoylphorbol 13-acetate', '14:0', 'PMA',

drawing.json moved (9): styles.auto.W: 3167 -> 2857; styles.auto.crossings: 14 -> 22; styles.bands.W: 3167 -> 2857; styles.bands.crossings: 14 -> 22; styles.cell.W: 3867 -> 3027; styles.cell.crossings: 18 -> 26; styles.spine.H: 3080 -> 2822; styles.spine.W: 3348 -> 3008; styles.spine.crossings: 38 -> 35


## menaquinone

Counts per check that moved: drawing_vs_sbml error 1 -> 0; invariants:sbml_layout info 1 -> 0; names error 2 -> 0

Only in A (gone in B) (4):
- [error] drawing_vs_sbml: molecule DMK: one drawn molecule in one place is 2 SBML species: 'DMK' in 'intracellular', 'demethylmenaquinone' in 'intracellular'
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_cell
- [error] names: compound row 5: displayed name '2-Succinylbenzoyl-CoA' is a database name, not the paper's name 'OSB-CoA', and not a name or synonym its mapped record carries ("{'-': 'OSB-CoA'}", '2sbCoA', 'OSB-CoA')
- [error] names: compound row 6: displayed name '1,4-dihydroxy-2-naphthoyl-CoA' is a database name, not the paper's name 'DHNA-CoA', and not a name or synonym its mapped record carries ("{'-': 'DHNA-CoA'}", '14D2NC', 'DHNA-CoA')

drawing.json moved (5): styles.auto.W: 2414 -> 2331; styles.bands.W: 2414 -> 2331; styles.cell.W: 2528 -> 2444; styles.spine.H: 702 -> 624; styles.spine.W: 2371 -> 2333


## sour-taste

Counts per check that moved: invariants:sbml_layout info 1 -> 0

Only in A (gone in B) (3):
- [info] invariants:sbml_layout: sbml compartments: 7 compartments without a layout glyph: c_apical, c_apical_membrane, c_apical_membrane_type_iii_cells, c_apical_type_iii_cells, c_cytosol, c_synapse
- [error] invariants:transport_same_place: sbml t_5: 'Hydrogen Ion' moves from and to 'cell'
- [error] invariants:transport_same_place: transport #4 'OTOP1-mediated H+ permeation': 'Hydrogen Ion' moves from and to 'cell'

Only in B (new) (2):
- [error] invariants:transport_same_place: sbml t_5: 'H+' moves from and to 'location not stated'
- [error] invariants:transport_same_place: transport #4 'OTOP1-mediated H+ permeation': 'H+' moves from and to 'location not stated'

drawing.json moved (11): styles.auto.H: 974 -> 1034; styles.auto.W: 603 -> 703; styles.auto.style_drawn: bands -> cell; styles.bands.H: 974 -> 1002; styles.bands.W: 603 -> 551; styles.bands.crossings: 0 -> 1; styles.cell.H: 1252 -> 1034; styles.cell.W: 545 -> 703; styles.spine.W: 510 -> 482; styles.spine.crossings: 1 -> 0; styles.spine.labels_truncated: 0 -> 2


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: chlorophyll_cell (x0.85), lipid-a_auto (x0.75), lipid-a_bands (x0.75), lipid-a_cell (x0.60), lipid-a_spine (x0.71)

sha256 of every checks.json, A then B:
- oq50-base9 ceramide-sphingolipid 519146e7decebbf98f73aafe22f831d808c90cb8eb57681897f6ae48857c940d
- oq50-head9d ceramide-sphingolipid e08a9c2f2af37f75f5b207160a83d4ec495b18afe19616728a9d92c4fe424a7c
- oq50-base9 chlorophyll 7cfe90b13f442741625fe3bc486afad5a9f9ac09c9e6547009012b27abce41d8
- oq50-head9d chlorophyll e6b22ab13aea7e5d707f5f6bdc3dbedc8ea5c3f1ff778d78dd81d1f61c0705c6
- oq50-base9 coenzyme-a 5ed2fbcd282abbc61af0fd7f11c4fef4d3ca2ef514d5d161919564dd2122d027
- oq50-head9d coenzyme-a 0fb12c17c456eac7bec3980e3e8e40469cded9da041af8d6e62f9ada9170dff1
- oq50-base9 ent-item6 691e04d9f7552d168fccd79219dc219d4434e3104170776203b7081a3b493386
- oq50-head9d ent-item6 e99bded1118acb224b6e5252f375ec523f73bbbf9b9ffb7e3b95c954fc30d026
- oq50-base9 enterobactin 0ccba0c05a3f99598e634bf12a4e082c4143920c1cbf02b4e2c35cd46e5c2697
- oq50-head9d enterobactin 1608d8eca49e91485193c1b118ee5b39fb32fafcc715b49f73e0c6759e42fbe6
- oq50-base9 furochromone 0af50d43cada3406c88d65566799dbdd93a2e9637985386c43c1f7c0fcbdce56
- oq50-head9d furochromone bf7c865c4ca23b10de5a7ed46a0d454a6205a6bc90ec8a2dc1e2550b16696c29
- oq50-base9 lipid-a 6204657d0f9c9385999e3cd361f687daff3f2342cff41120301e1213c256c16f
- oq50-head9d lipid-a 23c318875bd5f44a79a84cf0868f13515df46901a8cf801738a48e70a6dc6cee
- oq50-base9 menaquinone 3fa6b6bd4e9bedfa4f522f478da7ede565caebd32ee8aabfa17e6938cecb3d65
- oq50-head9d menaquinone d33e6c1850a7a8dead87c7fe970aec5a4ac79d6b2e14e384c2d3f5c0c778dd78
- oq50-base9 sour-taste 2d000746848dded7a1a7359bc49a5bc072392978b09d66c5f6606f85aef0d891
- oq50-head9d sour-taste c72194de971c520b9a2b0d8730a8071d475572da67f57615e95f50f4c88d77dd
