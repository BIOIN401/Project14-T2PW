# Kit comparison: A=oq50-base5 -> B=oq50-head5d

oq50-base5: tree: C:/t/oq/OQ-50-base | sha: 4e3f98dbdea7a543ec6a04d548ce93d49849fe95
oq50-head5d: tree: C:/t/oq/OQ-50 | sha: d5d0722561a916d77a76e1e2654e75bba1f66fc3

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 74 -> 9 | 1 -> 1 | 66 | 0 |
| biotin | differs | 15 -> 10 | 13 -> 9 | 13 | 2 |
| irinotecan | differs | 39 -> 2 | 14 -> 14 | 40 | 2 |
| irinotecan_live | differs | 22 -> 2 | 10 -> 10 | 21 | 0 |
| urea_cycle | differs | 30 -> 25 | 12 -> 12 | 11 | 5 |

## artemisinin

Counts per check that moved: drawing_vs_sbml error 65 -> 0; invariants:sbml_layout info 1 -> 0

Only in A (gone in B) (66):
- [error] drawing_vs_sbml: R1 (payload 0): catalyst 'AaDHAADH': the drawing places it in 'glandular trichomes', the SBML (r_1) in 'cell line'
- [error] drawing_vs_sbml: R1 (payload 0): catalyst 'AaDHAADH(P26L)': the drawing places it in 'glandular trichomes', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0): product 'dihydroartemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_1) in 'cell line'
- [error] drawing_vs_sbml: R1 (payload 0): substrate 'artemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_1) in 'cell line'
- [error] drawing_vs_sbml: R10 (payload 9): catalyst 'FPS': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cytoplasm'
- [error] drawing_vs_sbml: R10 (payload 9): product 'farnesyl diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cell'
- [error] drawing_vs_sbml: R10 (payload 9): substrate 'dimethylallyl pyrophosphate': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cell'
- [error] drawing_vs_sbml: R10 (payload 9): substrate 'isopentenyl pyrophosphate': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cell'
- [error] drawing_vs_sbml: R11 (payload 10): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_11) in 'cell'
- [error] drawing_vs_sbml: R11 (payload 10): product 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_11) in 'cell'
- [error] drawing_vs_sbml: R11 (payload 10): substrate 'amorpha-4,11-diene': the drawing places it in 'glandular trichomes', the SBML (r_11) in 'cell'
- [error] drawing_vs_sbml: R12 (payload 11): catalyst 'ADH1': the drawing places it in 'glandular trichomes', the SBML (r_12) in 'cytoplasm'
- [error] drawing_vs_sbml: R12 (payload 11): product 'artemisinic alcohol': the drawing places it in 'glandular trichomes', the SBML (r_12) in 'cell'
- [error] drawing_vs_sbml: R12 (payload 11): substrate 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_12) in 'cell'
- [error] drawing_vs_sbml: R2 (payload 1): catalyst 'AaDHAADH': the drawing places it in 'glandular trichomes', the SBML (r_2) in 'cell line'
- [error] drawing_vs_sbml: R2 (payload 1): product 'artemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_2) in 'cell line'
- [error] drawing_vs_sbml: R2 (payload 1): substrate 'dihydroartemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_2) in 'cell line'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'ADS': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: R3 (payload 2): product 'amorpha-4,11-diene': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: R3 (payload 2): product 'diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): substrate 'farnesyl diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: R4 (payload 3): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R4 (payload 3): product 'artemisinol': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R4 (payload 3): substrate 'amorpha-4,11-diene': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'ALDH1': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): product 'artemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell line'
- [error] drawing_vs_sbml: R5 (payload 4): substrate 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'DBR2': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R6 (payload 5): product 'NADP+': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): product 'dihydroartemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'H+': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'NADPH': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'ALDH1': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'AaDHAADH': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell line'
- [error] drawing_vs_sbml: R7 (payload 6): product 'dihydroartemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell line'
- [error] drawing_vs_sbml: R7 (payload 6): substrate 'dihydroartemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'ADH1': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'cytoplasm'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'cell'
- [error] drawing_vs_sbml: R8 (payload 7): product 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'cell'
- [error] drawing_vs_sbml: R8 (payload 7): substrate 'artemisinol': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'cell'
- [error] drawing_vs_sbml: R9 (payload 8): substrate 'dihydroartemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_9) in 'cell line'
- [error] drawing_vs_sbml: molecule ADH1: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cytoplasm'
- [error] drawing_vs_sbml: molecule ADS: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule ALDH1: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule AaDHAADH: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell line'
- [error] drawing_vs_sbml: molecule AaDHAADH(P26L): the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule CYP71AV1: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule DBR2: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule FPS: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cytoplasm'
- [error] drawing_vs_sbml: molecule H+: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule NADP+: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule NADPH: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule amorpha-4,11-diene: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule artemisinic acid: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell line'
- [error] drawing_vs_sbml: molecule artemisinic alcohol: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule artemisinic aldehyde: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule artemisinol: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule dihydroartemisinic acid: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell line'
- ... 6 more

drawing.json moved (17): styles.auto.H: 924 -> 968; styles.auto.W: 2434 -> 2482; styles.auto.backward_products: 1 -> 0; styles.auto.duplicate_names: 0 -> 2; styles.bands.H: 752 -> 852; styles.bands.W: 2180 -> 2250; styles.bands.backward_products: 1 -> 0; styles.bands.duplicate_names: 0 -> 2; styles.bands.node_overlaps: 0 -> 1; styles.cell.H: 924 -> 968; styles.cell.W: 2434 -> 2482; styles.cell.backward_products: 1 -> 0; styles.cell.duplicate_names: 0 -> 2; styles.spine.H: 760 -> 886; styles.spine.W: 2036 -> 2116; styles.spine.backward_products: 1 -> 0; styles.spine.duplicate_names: 0 -> 2


## biotin

Counts per check that moved: drawing_vs_sbml error 2 -> 0; invariants:duplicate_step error 5 -> 4; invariants:near_duplicate_names warning 2 -> 0; invariants:place_label error 1 -> 0; invariants:sbml_layout info 1 -> 0; invariants:unbalanced_step info 3 -> 2; names error 1 -> 0; names warning 2 -> 0

Only in A (gone in B) (13):
- [error] drawing_vs_sbml: molecule 7-keto-8-aminopelargonic acid: one drawn molecule in one place is 2 SBML species: '7-keto-8-aminopelargonic acid' in 'cytoplasm', '7-keto-8-aminopelarogonic acid' in 'cytoplasm'
- [error] drawing_vs_sbml: molecule dethiobiotin: one drawn molecule in one place is 2 SBML species: 'dethibiotin' in 'cytoplasm', 'dethiobiotin' in 'cytoplasm'
- [error] invariants:duplicate_step: transports: #0 'BioY-mediated biotin import', #1 'biotin import via BioY' move 'glycogen' from 'extracellular' to 'cytoplasm'
- [error] invariants:duplicate_step: transports: #2 'BioY-mediated biotin uptake', #3 'BioY-mediated biotin transport' move 'glycogen' from 'cell' to 'cytoplasm'
- [warning] invariants:duplicate_step_main: transports: #0 'BioY-mediated biotin import', #1 'biotin import via BioY', #2 'BioY-mediated biotin uptake', #3 'BioY-mediated biotin transport' all bring 'glycogen' into 'cytoplasm'
- [warning] invariants:near_duplicate_names: sbml species: '7-keto-8-aminopelargonic acid' and '7-keto-8-aminopelarogonic acid' differ by one or two letters: one molecule written two ways?
- [warning] invariants:near_duplicate_names: sbml species: 'dethibiotin' and 'dethiobiotin' differ by one or two letters: one molecule written two ways?
- [error] invariants:place_label: state 'extracellular': place 'cell' is not stated in the data, not database-backed and not marked as a default
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_cell_membrane
- [info] invariants:unbalanced_step: reaction #8 'BioB reaction': elements right minus left: {"H": -2, "S": 1} (no stoichiometry stated: counted as 1)
- [error] names: compound row 5: displayed name 'glycogen' is a database name, not the paper's name 'biotin', and not a name or synonym its mapped record carries ('Biotin', 'Coenzyme R', 'D-Biotin', 'Vitamin H')
- [warning] names: sbml species s_19_cytoplasm: species '7-keto-8-aminopelarogonic acid' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)
- [warning] names: sbml species s_20_cytoplasm: species 'dethibiotin' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)

Only in B (new) (2):
- [error] invariants:duplicate_step: transports: #0 'BioY-mediated biotin import', #1 'biotin import via BioY', #2 'BioY-mediated biotin uptake' move 'biotin' from 'extracellular' to 'cytoplasm'
- [warning] invariants:duplicate_step_main: transports: #0 'BioY-mediated biotin import', #1 'biotin import via BioY', #2 'BioY-mediated biotin uptake', #3 'BioY-mediated biotin transport' all bring 'biotin' into 'cytoplasm'

drawing.json moved (3): styles.cell.H: 944 -> 854; styles.cell.crossings: 1 -> 0; styles.spine.W: 1499 -> 1502


## irinotecan

Counts per check that moved: drawing_vs_sbml error 36 -> 0; invariants:place_label error 1 -> 0; invariants:sbml_layout info 1 -> 0

Only in A (gone in B) (40):
- [error] drawing_vs_sbml: R1 (payload 0,7): catalyst 'Cocaine esterase': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0,7): catalyst 'Liver carboxylesterase 1': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0,7): product 'SN-38': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0,7): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): catalyst 'UDP-glucuronosyltransferase 1-1': the drawing places it in 'liver', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): catalyst 'UDP-glucuronosyltransferase 1-9': the drawing places it in 'liver', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): product 'SN-38G': the drawing places it in 'liver', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): substrate 'SN-38': the drawing places it in 'liver', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2,3): catalyst 'Cytochrome P450 3A4': the drawing places it in 'liver', the SBML (r_3/r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2,3): catalyst 'Cytochrome P450 3A5': the drawing places it in 'liver', the SBML (r_3/r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2,3): product 'APC': the drawing places it in 'liver', the SBML (r_3/r_4) in 'blood'
- [error] drawing_vs_sbml: R3 (payload 2,3): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_3/r_4) in 'blood'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'Cytochrome P450 3A4': the drawing places it in 'liver', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'Cytochrome P450 3A5': the drawing places it in 'liver', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): product 'M4': the drawing places it in 'liver', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'Cytochrome P450 3A4': the drawing places it in 'liver', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'Cytochrome P450 3A5': the drawing places it in 'liver', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): product 'NPC': the drawing places it in 'liver', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: molecule APC: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'blood'
- [error] drawing_vs_sbml: molecule Cocaine esterase: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule Cytochrome P450 3A4: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule Cytochrome P450 3A5: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule Liver carboxylesterase 1: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule M4: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule NPC: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule SN-38: the drawing shows it in 'bile' and 'gut lumen' and 'liver'; the SBML has 4 species of it, in 'bile' and 'gut lumen' and 'liver' and 'unspecified location'
- [error] drawing_vs_sbml: molecule SN-38G: the drawing shows it in 'bile' and 'gut lumen' and 'liver'; the SBML has 4 species of it, in 'bile' and 'gut lumen' and 'liver' and 'unspecified location'
- [error] drawing_vs_sbml: molecule UDP-glucuronosyltransferase 1-1: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule UDP-glucuronosyltransferase 1-9: the drawing shows it in 'liver'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule irinotecan (CPT-11): the drawing shows it in 'bile' and 'gut lumen' and 'liver'; the SBML has 5 species of it, in 'bile' and 'blood' and 'gut lumen' and 'liver' and 'unspecified location'
- [error] drawing_vs_sbml: molecule ketoconazole: drawn in 'liver' but has no SBML species
- [error] drawing_vs_sbml: molecule lopinavir: drawn in 'liver' but has no SBML species
- [error] drawing_vs_sbml: molecule ritonavir: drawn in 'liver' but has no SBML species
- [error] drawing_vs_sbml: molecule sorafenib: drawn in 'liver' but has no SBML species
- [error] invariants:duplicate_step: reactions: #0 'CPT-11 activation to SN-38', #7 'CES2-mediated conversion of irinotecan to SN-38' are the same substrates and products in the same place (liver): irinotecan (CPT-11) -> SN-38
- [error] invariants:duplicate_step: reactions: #2 'CYP3A4-mediated oxidation of irinotecan to APC', #3 'CYP3A5-mediated oxidation of irinotecan to APC' are the same substrates and products in the same place (liver): irinotecan (CPT-11) -> APC
- [error] invariants:place_label: state 'blood state': place 'cell' is not stated in the data, not database-backed and not marked as a default
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_intestine

Only in B (new) (2):
- [error] invariants:duplicate_step: reactions: #0 'CPT-11 activation to SN-38', #7 'CES2-mediated conversion of irinotecan to SN-38' are the same substrates and products in the same place (location not stated): irinotecan (CPT-11) -> SN-38
- [error] invariants:duplicate_step: reactions: #2 'CYP3A4-mediated oxidation of irinotecan to APC', #3 'CYP3A5-mediated oxidation of irinotecan to APC' are the same substrates and products in the same place (location not stated): irinotecan (CPT-11) -> APC

drawing.json moved (17): styles.auto.H: 1662 -> 1364; styles.auto.W: 1162 -> 1237; styles.auto.crossings: 7 -> 16; styles.auto.duplicate_names: 6 -> 9; styles.auto.style_drawn: spine -> cell; styles.bands.H: 1844 -> 1212; styles.bands.W: 1080 -> 846; styles.bands.crossings: 18 -> 19; styles.bands.duplicate_names: 6 -> 9; styles.cell.H: 1950 -> 1364; styles.cell.W: 1162 -> 1237; styles.cell.crossings: 17 -> 16; styles.cell.duplicate_names: 6 -> 9; styles.spine.H: 1662 -> 1268; styles.spine.W: 1162 -> 1087; styles.spine.crossings: 7 -> 26; styles.spine.duplicate_names: 6 -> 9


## irinotecan_live

Counts per check that moved: drawing_vs_sbml error 20 -> 0; invariants:sbml_layout info 1 -> 0

Only in A (gone in B) (21):
- [error] drawing_vs_sbml: R1 (payload 0): catalyst 'Cocaine esterase': the drawing places it in 'blood', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0): catalyst 'Liver carboxylesterase 1': the drawing places it in 'blood', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): catalyst 'UDP-glucuronosyltransferase 1-1': the drawing places it in 'blood', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): catalyst 'UDP-glucuronosyltransferase 1-9': the drawing places it in 'blood', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'Cytochrome P450 3A4': the drawing places it in 'blood', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'Cytochrome P450 3A5': the drawing places it in 'blood', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): product 'APC': the drawing places it in 'blood', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: molecule APC: the drawing shows it in 'blood'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule Cocaine esterase: the drawing shows it in 'blood'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule Cytochrome P450 3A4: the drawing shows it in 'blood'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule Cytochrome P450 3A5: the drawing shows it in 'blood'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule Liver carboxylesterase 1: the drawing shows it in 'blood'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule M4: drawn in 'blood' but has no SBML species
- [error] drawing_vs_sbml: molecule NPC: drawn in 'blood' but has no SBML species
- [error] drawing_vs_sbml: molecule UDP-glucuronosyltransferase 1-1: the drawing shows it in 'blood'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule UDP-glucuronosyltransferase 1-9: the drawing shows it in 'blood'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule ketoconazole: drawn in 'blood' but has no SBML species
- [error] drawing_vs_sbml: molecule lopinavir: drawn in 'blood' but has no SBML species
- [error] drawing_vs_sbml: molecule ritonavir: drawn in 'blood' but has no SBML species
- [error] drawing_vs_sbml: molecule sorafenib: drawn in 'blood' but has no SBML species
- [info] invariants:sbml_layout: sbml compartments: 5 compartments without a layout glyph: c_bile, c_endoplasmic_reticulum, c_endoplasmic_reticulum_membrane, c_intestine, c_plasma

drawing.json moved (12): styles.auto.H: 1036 -> 756; styles.auto.W: 1087 -> 889; styles.auto.crossings: 1 -> 5; styles.bands.H: 1036 -> 756; styles.bands.W: 1087 -> 889; styles.bands.crossings: 1 -> 5; styles.cell.H: 1248 -> 968; styles.cell.W: 1137 -> 842; styles.cell.crossings: 1 -> 6; styles.spine.H: 960 -> 844; styles.spine.W: 969 -> 761; styles.spine.crossings: 2 -> 15


## urea_cycle

Counts per check that moved: drawing_vs_sbml error 1 -> 0; invariants:sbml_layout info 1 -> 0; names error 4 -> 0

Only in A (gone in B) (11):
- [error] drawing_vs_sbml: molecule CPS1: drawn in 'mitochondrial matrix' but has no SBML species
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): Acetyl-CoA + glutamate -> CoA + H+ + N-Acetyl-L-glutamic acid
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same place (cytosol (hepatocyte)): Water + arginine -> ornithine + urea
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction', #15 'ARG1 reaction' are the same substrates and products in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (hepatocyte)): Water + argi
- [warning] invariants:duplicate_step_main: reactions: #1 'CPS1 reaction', #7 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same place (mitochondrial matrix (hepatocyte)): Hydrogen carbonate -> carbamoyl phosphate
- [warning] invariants:duplicate_step_main: reactions: #1 'CPS1 reaction', #7 'CPS1 reaction', #11 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix 
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cell, c_mitochondrial_matrix_hepatic_stellate_ce
- [error] names: compound row 1: displayed name 'Hydrogen carbonate' is a database name, not the paper's name 'bicarbonate', and not a name or synonym its mapped record carries ('Bicarbonate', 'bicarbonate')
- [error] names: compound row 25: displayed name 'Argininosuccinic acid' is a database name, not the paper's name 'argininosuccinate', and not a name or synonym its mapped record carries ('ASA', 'argininosuccinate')
- [error] names: compound row 7: displayed name 'Fumaric acid' is a database name, not the paper's name 'fumarate', and not a name or synonym its mapped record carries ('Fumarat', 'fumarate')
- [error] names: compound row 9: displayed name 'N-Acetyl-L-glutamic acid' is a database name, not the paper's name 'N-acetylglutamate', and not a name or synonym its mapped record carries ('N-acetylglutamate', 'NAcGlu')

Only in B (new) (5):
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): Acetyl-CoA + glutamate -> CoA + H+ + N-acetylglutamate
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same place (cytosol (hepatocyte)): H2O + arginine -> ornithine + urea
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction', #15 'ARG1 reaction' are the same substrates and products in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (hepatocyte)): H2O + argini
- [warning] invariants:duplicate_step_main: reactions: #1 'CPS1 reaction', #7 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same place (mitochondrial matrix (hepatocyte)): bicarbonate -> carbamoyl phosphate
- [warning] invariants:duplicate_step_main: reactions: #1 'CPS1 reaction', #7 'CPS1 reaction', #11 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix 

drawing.json moved (19): styles.auto.H: 2948 -> 1464; styles.auto.W: 2448 -> 4353; styles.auto.backward_products: 3 -> 6; styles.auto.crossings: 9 -> 11; styles.auto.node_overlaps: 0 -> 1; styles.auto.style_drawn: bands -> cell; styles.bands.H: 2948 -> 2528; styles.bands.W: 2448 -> 2221; styles.bands.backward_products: 3 -> 6; styles.bands.crossings: 9 -> 12; styles.cell.H: 1674 -> 1464; styles.cell.W: 5108 -> 4353; styles.cell.backward_products: 3 -> 6; styles.cell.crossings: 13 -> 11; styles.cell.node_overlaps: 0 -> 1; styles.spine.H: 2080 -> 1814; styles.spine.W: 2660 -> 2334; styles.spine.backward_products: 3 -> 8; styles.spine.crossings: 40 -> 76


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.70), urea_cycle_bands (x0.85), urea_cycle_cell (x0.79), urea_cycle_spine (x0.97)

sha256 of every checks.json, A then B:
- oq50-base5 artemisinin c7afcd068e78a358e60cd1e6ca8029e3e4e16e6165bc15613ef19b587911edf9
- oq50-head5d artemisinin bb0783429a5ddaa27661eef90f85d7c6904b0574f7adcd1d4e74ecdef6ddd4e7
- oq50-base5 biotin 24c4c02bda7b4485195a937ac232d5fe0267c613514164173501ce0c49828732
- oq50-head5d biotin 0c3555ecc05a9a442114b1772722689cc831ce6558082f0a414be2e300c1977b
- oq50-base5 irinotecan b3f354b0672ed68953130cfe52007f3e6483bd8b68ea132dbd96c3e44e57c04f
- oq50-head5d irinotecan e68f517e77fc60c3ee8533bc967f71540b49e6718633ae1734890e97f81eedd5
- oq50-base5 irinotecan_live 212059db38d093bf0a1b824fc3bcdeac2068ff8960dc3b0344e630fdf788a47c
- oq50-head5d irinotecan_live 5c280825fb0a8da2175d2e7322856a0f9165ca07753aafe1e92dccb92975a7ba
- oq50-base5 urea_cycle cf08f12dfbe8b59437fb79149c12cd6ce68089d6642cb60aa2a8d0a15ffa4625
- oq50-head5d urea_cycle d3eea992ca8d782d73296a06671e38ef21c9f4c010c4e380b74437188783d30d
