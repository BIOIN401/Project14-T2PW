# Kit comparison: A=oq41-kit2-off -> B=oq41-kit2-on

oq41-kit2-off: tree: C:/t/oq/OQ-41-kit | sha: 7865d9d07fece2549c26387127f65da16ded65fc
oq41-kit2-on: tree: C:/t/oq/OQ-41-kit | sha: 7865d9d07fece2549c26387127f65da16ded65fc

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 74 -> 68 | 1 -> 1 | 40 | 33 |
| biotin | differs | 15 -> 8 | 13 -> 9 | 16 | 3 |
| irinotecan | differs | 39 -> 37 | 14 -> 14 | 21 | 17 |
| urea_cycle | differs | 33 -> 26 | 12 -> 10 | 19 | 10 |

## artemisinin

Counts per check that moved: drawing_vs_sbml error 65 -> 59; invariants:unbalanced_step info 2 -> 1

Only in A (gone in B) (40):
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
- [error] drawing_vs_sbml: R4 (payload 3): product 'artemisinol': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R4 (payload 3): substrate 'amorpha-4,11-diene': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'ALDH1': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): product 'artemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell line'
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
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 29 participant references
- [info] invariants:unbalanced_step: reaction #10 'CYP71AV1 reaction': elements right minus left: {"H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'AO oxidation to AA': elements right minus left: {"O": 1} (not anchored; no stoichiometry stated: counted as 1)

Only in B (new) (33):
- [error] drawing_vs_sbml: R10 (payload 9): catalyst 'ADH1': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cytoplasm'
- [error] drawing_vs_sbml: R10 (payload 9): product 'artemisinic alcohol': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cell'
- [error] drawing_vs_sbml: R10 (payload 9): substrate 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cell'
- [error] drawing_vs_sbml: R2 (payload 1): catalyst 'ADS': the drawing places it in 'glandular trichomes', the SBML (r_2) in 'cell'
- [error] drawing_vs_sbml: R2 (payload 1): product 'amorpha-4,11-diene': the drawing places it in 'glandular trichomes', the SBML (r_2) in 'cell'
- [error] drawing_vs_sbml: R2 (payload 1): product 'diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_2) in 'unspecified location'
- [error] drawing_vs_sbml: R2 (payload 1): substrate 'farnesyl diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_2) in 'cell'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: R3 (payload 2): product 'artemisinol': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: R3 (payload 2): substrate 'amorpha-4,11-diene': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: R4 (payload 3): catalyst 'ALDH1': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R4 (payload 3): product 'artemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell line'
- [error] drawing_vs_sbml: R4 (payload 3): substrate 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'DBR2': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): product 'NADP+': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): product 'dihydroartemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): substrate 'H+': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): substrate 'NADPH': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'ALDH1': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'AaDHAADH': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell line'
- [error] drawing_vs_sbml: R6 (payload 5): product 'dihydroartemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell line'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'dihydroartemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'ADH1': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cytoplasm'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): product 'artemisinic aldehyde': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): substrate 'artemisinol': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R8 (payload 7): substrate 'dihydroartemisinic acid': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'cell line'
- [error] drawing_vs_sbml: R9 (payload 8): catalyst 'FPS': the drawing places it in 'glandular trichomes', the SBML (r_9) in 'cytoplasm'
- [error] drawing_vs_sbml: R9 (payload 8): product 'farnesyl diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_9) in 'cell'
- [error] drawing_vs_sbml: R9 (payload 8): substrate 'dimethylallyl pyrophosphate': the drawing places it in 'glandular trichomes', the SBML (r_9) in 'cell'
- [error] drawing_vs_sbml: R9 (payload 8): substrate 'isopentenyl pyrophosphate': the drawing places it in 'glandular trichomes', the SBML (r_9) in 'cell'
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 25 participant references
- [info] invariants:unbalanced_step: reaction #3 'AO oxidation to AA': elements right minus left: {"O": 1} (not anchored; no stoichiometry stated: counted as 1)

drawing.json moved (12): styles.auto.H: 924 -> 780; styles.auto.backward_products: 1 -> 0; styles.auto.products: 14 -> 12; styles.bands.H: 752 -> 916; styles.bands.W: 2180 -> 1343; styles.bands.backward_products: 1 -> 0; styles.bands.products: 14 -> 12; styles.cell.H: 924 -> 780; styles.cell.backward_products: 1 -> 0; styles.cell.products: 14 -> 12; styles.spine.backward_products: 1 -> 0; styles.spine.products: 14 -> 12


## biotin

Counts per check that moved: drawing_vs_sbml error 2 -> 0; invariants:duplicate_step error 5 -> 0; invariants:near_duplicate_names warning 2 -> 0; invariants:transport_without_transporter warning 4 -> 2; invariants:unbalanced_step info 3 -> 1

Only in A (gone in B) (16):
- [error] drawing_vs_sbml: molecule 7-keto-8-aminopelargonic acid: one drawn molecule in one place is 2 SBML species: '7-keto-8-aminopelargonic acid' in 'cytoplasm', '7-keto-8-aminopelarogonic acid' in 'cytoplasm'
- [error] drawing_vs_sbml: molecule dethiobiotin: one drawn molecule in one place is 2 SBML species: 'dethibiotin' in 'cytoplasm', 'dethiobiotin' in 'cytoplasm'
- [error] invariants:duplicate_step: reactions: #1 'pimeloyl-CoA to KAPA (BioF)', #5 'BioF reaction' are the same substrates and products in the same place (cytoplasm): pimeloyl-CoA -> 7-keto-8-aminopelargonic acid
- [error] invariants:duplicate_step: reactions: #2 'KAPA to DAPA (BioA)', #6 'BioA reaction' are the same substrates and products in the same place (cytoplasm): 7-keto-8-aminopelargonic acid -> 7,8-diaminopelargonic acid
- [error] invariants:duplicate_step: reactions: #3 'DAPA to DTB (BioD)', #7 'BioD reaction' are the same substrates and products in the same place (cytoplasm): 7,8-diaminopelargonic acid -> dethiobiotin
- [error] invariants:duplicate_step: transports: #0 'BioY-mediated biotin import', #1 'biotin import via BioY' move 'glycogen' from 'extracellular' to 'cytoplasm'
- [error] invariants:duplicate_step: transports: #2 'BioY-mediated biotin uptake', #3 'BioY-mediated biotin transport' move 'glycogen' from 'cell' to 'cytoplasm'
- [warning] invariants:duplicate_step_main: transports: #0 'BioY-mediated biotin import', #1 'biotin import via BioY', #2 'BioY-mediated biotin uptake', #3 'BioY-mediated biotin transport' all bring 'glycogen' into 'cytoplasm'
- [warning] invariants:near_duplicate_names: sbml species: '7-keto-8-aminopelargonic acid' and '7-keto-8-aminopelarogonic acid' differ by one or two letters: one molecule written two ways?
- [warning] invariants:near_duplicate_names: sbml species: 'dethibiotin' and 'dethiobiotin' differ by one or two letters: one molecule written two ways?
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 33 participant references
- [warning] invariants:transport_without_transporter: transport #1 'biotin import via BioY': no transporter is attached
- [warning] invariants:transport_without_transporter: transport #2 'BioY-mediated biotin uptake': no transporter is attached
- [warning] invariants:transport_without_transporter: transport #3 'BioY-mediated biotin transport': no transporter is attached
- [info] invariants:unbalanced_step: reaction #7 'BioD reaction': elements right minus left: {"C": 1, "H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #8 'BioB reaction': elements right minus left: {"H": -2, "S": 1} (not anchored; no stoichiometry stated: counted as 1)

Only in B (new) (3):
- [warning] invariants:duplicate_step_main: transports: #0 'BioY-mediated biotin import', #1 'BioY-mediated biotin transport' all bring 'glycogen' into 'cytoplasm'
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 21 participant references
- [warning] invariants:transport_without_transporter: transport #1 'BioY-mediated biotin transport': no transporter is attached

score.json moved (3): completion.counts.not_anchored: 4 -> 3; completion.counts.partial: 0 -> 1; totals.completion_ok: 6 -> 5

drawing.json moved (14): styles.auto.H: 816 -> 668; styles.auto.W: 1636 -> 875; styles.auto.products: 10 -> 9; styles.auto.style_drawn: bands -> spine; styles.bands.H: 816 -> 744; styles.bands.W: 1636 -> 1629; styles.bands.products: 10 -> 9; styles.cell.H: 944 -> 872; styles.cell.crossings: 1 -> 0; styles.cell.products: 10 -> 9; styles.spine.H: 568 -> 668; styles.spine.W: 1499 -> 875; styles.spine.crossings: 2 -> 0; styles.spine.products: 10 -> 9


## irinotecan

Counts per check that moved: invariants:duplicate_step error 2 -> 0; invariants:unbalanced_step info 7 -> 5

Only in A (gone in B) (21):
- [error] drawing_vs_sbml: R1 (payload 0,7): catalyst 'Cocaine esterase': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0,7): catalyst 'Liver carboxylesterase 1': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0,7): product 'SN-38': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0,7): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_1/r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2,3): catalyst 'Cytochrome P450 3A4': the drawing places it in 'liver', the SBML (r_3/r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2,3): catalyst 'Cytochrome P450 3A5': the drawing places it in 'liver', the SBML (r_3/r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2,3): product 'APC': the drawing places it in 'liver', the SBML (r_3/r_4) in 'blood'
- [error] drawing_vs_sbml: R3 (payload 2,3): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_3/r_4) in 'blood'
- [error] drawing_vs_sbml: R6 (payload 5): product 'M4': the drawing places it in 'liver', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'Cytochrome P450 3A4': the drawing places it in 'liver', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'Cytochrome P450 3A5': the drawing places it in 'liver', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): product 'NPC': the drawing places it in 'liver', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_7) in 'unspecified location'
- [error] invariants:duplicate_step: reactions: #0 'CPT-11 activation to SN-38', #7 'CES2-mediated conversion of irinotecan to SN-38' are the same substrates and products in the same place (liver): irinotecan (CPT-11) -> SN-38
- [error] invariants:duplicate_step: reactions: #2 'CYP3A4-mediated oxidation of irinotecan to APC', #3 'CYP3A5-mediated oxidation of irinotecan to APC' are the same substrates and products in the same place (liver): irinotecan (CPT-11) -> APC
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 28 participant references
- [info] invariants:unbalanced_step: reaction #0 'CPT-11 activation to SN-38': elements right minus left: {"C": -11, "H": -18, "N": -2, "O": -1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #3 'CYP3A5-mediated oxidation of irinotecan to APC': elements right minus left: {"C": -25, "H": -17, "N": -1, "O": -6} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'SN-38G deconjugation by GUS': elements right minus left: {"C": -6, "H": -8, "O": -6} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #6 'CPT-11 oxidation to NPC': elements right minus left: {"C": -5, "H": -8} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #7 'CES2-mediated conversion of irinotecan to SN-38': elements right minus left: {"C": -11, "H": -18, "N": -2, "O": -1} (not anchored; no stoichiometry stated: counted as 1)

Only in B (new) (17):
- [error] drawing_vs_sbml: R1 (payload 0): catalyst 'Cocaine esterase': the drawing places it in 'liver', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0): catalyst 'Liver carboxylesterase 1': the drawing places it in 'liver', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0): product 'SN-38': the drawing places it in 'liver', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R1 (payload 0): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_1) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'Cytochrome P450 3A4': the drawing places it in 'liver', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'Cytochrome P450 3A5': the drawing places it in 'liver', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): product 'APC': the drawing places it in 'liver', the SBML (r_3) in 'blood'
- [error] drawing_vs_sbml: R3 (payload 2): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_3) in 'blood'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'Cytochrome P450 3A4': the drawing places it in 'liver', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'Cytochrome P450 3A5': the drawing places it in 'liver', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): product 'M4': the drawing places it in 'liver', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): substrate 'irinotecan (CPT-11)': the drawing places it in 'liver', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): product 'NPC': the drawing places it in 'liver', the SBML (r_6) in 'cell'
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 24 participant references
- [info] invariants:unbalanced_step: reaction #0 'CES2-mediated conversion of irinotecan to SN-38': elements right minus left: {"C": -11, "H": -18, "N": -2, "O": -1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #3 'SN-38G deconjugation by GUS': elements right minus left: {"C": -6, "H": -8, "O": -6} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #5 'CPT-11 oxidation to NPC': elements right minus left: {"C": -5, "H": -8} (not anchored; no stoichiometry stated: counted as 1)

drawing.json moved (2): styles.bands.H: 1844 -> 1820; styles.cell.H: 1950 -> 1926


## urea_cycle

Counts per check that moved: invariants:duplicate_step error 8 -> 1; invariants:duplicate_step_main warning 4 -> 3; invariants:transport_without_transporter warning 2 -> 1

Only in A (gone in B) (19):
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are anchored to the same Rhea record RHEA:24292 in the same place (mitochondrial matrix (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): Acetyl-CoA + glutamate -> CoA + H+ + N-Acetyl-L-glutamic acid
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are anchored to the same Rhea record RHEA:19513 in the same place (mitochondrial matrix (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): carbamoyl phosphate + ornithine -> H+ + Pi + citrulline
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are anchored to the same Rhea record RHEA:20569 in the same place (cytosol (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same place (cytosol (hepatocyte)): Water + arginine -> ornithine + urea
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction', #15 'ARG1 reaction' are the same substrates and products in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (hepatocyte)): Water + argi
- [error] invariants:duplicate_step: transports: #0 'citrulline transport from mitochondrial matrix state to cytosolic state', #1 'citrulline transport from hepatocyte mitochondrial matrix state to hepatocyte cytosol state' move 'citrulline' from 'mitochondrial matrix (hepatocyt
- [warning] invariants:duplicate_step_main: reactions: #1 'CPS1 reaction', #7 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same place (mitochondrial matrix (hepatocyte)): Hydrogen carbonate -> carbamoyl phosphate
- [warning] invariants:duplicate_step_main: reactions: #1 'CPS1 reaction', #7 'CPS1 reaction', #11 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix 
- [warning] invariants:duplicate_step_main: reactions: #2 'OTC reaction', #8 'OTC reaction', #12 'OTC reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix / m
- [warning] invariants:duplicate_step_main: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction', #15 'ARG1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (h
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 122 participant references
- [warning] invariants:transport_without_transporter: transport #0 'citrulline transport from mitochondrial matrix state to cytosolic state': no transporter is attached
- [warning] invariants:transport_without_transporter: transport #1 'citrulline transport from hepatocyte mitochondrial matrix state to hepatocyte cytosol state': no transporter is attached
- [info] invariants:unbalanced_step: reaction #22 'soluble guanylate cyclase reaction': elements right minus left: {"H": -4, "O": -7, "P": -2} (not anchored; no stoichiometry stated: counted as 1)
- [error] model_vs_drawing: svg spine: selfcheck: core: enzyme 'glutamine synthetase' stands next to step R3, which it does not catalyse
- [error] model_vs_drawing: svg spine: selfcheck: full: enzyme 'glutamine synthetase' stands next to step R3, which it does not catalyse
- [error] model_vs_drawing: svg spine: selfcheck: full: line R22 sub compound:cmp_22 runs through 'arginine [compound]', which it does not end at

Only in B (new) (10):
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (hepatocyte)): Water + arginine -> ornithine + u
- [warning] invariants:duplicate_step_main: reactions: #1 'OTC reaction', #7 'OTC reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix / mitochondrial matrix 
- [warning] invariants:duplicate_step_main: reactions: #3 'CPS1 reaction', #6 'CPS1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (mitochondrial matrix / mitochondrial matri
- [warning] invariants:duplicate_step_main: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same main substrates and products (cofactors ignored) in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (hepatocyte)): arginine
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 98 participant references
- [warning] invariants:transport_without_transporter: transport #0 'citrulline transport from hepatocyte mitochondrial matrix state to hepatocyte cytosol state': no transporter is attached
- [info] invariants:unbalanced_step: reaction #17 'soluble guanylate cyclase reaction': elements right minus left: {"H": -4, "O": -7, "P": -2} (not anchored; no stoichiometry stated: counted as 1)
- [error] model_vs_drawing: payload->drawing input: protein 'ARG2' is in the output model but not in the payload the drawing and the SBML are built from (dropped before drawing)
- [error] model_vs_drawing: svg spine: selfcheck: core: enzyme 'Carbamoyl-phosphate synthase [ammonia], ' stands next to step R13, which it does not catalyse
- [error] model_vs_drawing: svg spine: selfcheck: full: line R16 sub compound:cmp_3 runs through 'carbamoyl phosphate [compound]', which it does not end at

score.json moved (4): stated.enzymes.found: 12 -> 11; stated.enzymes.recall_pct: 80.0 -> 73.3; totals.stated_recall_pct: 37.7 -> 36.8; totals.wrongly_added: 1 -> 0

drawing.json moved (18): styles.auto.H: 2948 -> 2752; styles.auto.W: 2448 -> 2476; styles.auto.crossings: 9 -> 5; styles.auto.products: 55 -> 51; styles.bands.H: 2948 -> 2752; styles.bands.W: 2448 -> 2476; styles.bands.crossings: 9 -> 5; styles.bands.products: 55 -> 51; styles.cell.H: 1674 -> 1502; styles.cell.W: 5108 -> 5093; styles.cell.crossings: 13 -> 8; styles.cell.products: 55 -> 51; styles.spine.H: 2080 -> 1780; styles.spine.W: 2660 -> 2629; styles.spine.backward_products: 3 -> 6; styles.spine.crossings: 40 -> 46; styles.spine.node_overlaps: 0 -> 1; styles.spine.products: 55 -> 51


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.82), urea_cycle_bands (x0.82), urea_cycle_cell (x0.76), urea_cycle_spine (x0.94)

sha256 of every checks.json, A then B:
- oq41-kit2-off artemisinin ec7c06a022c8a475b4b6a73200ce249321dbe919534d422525758059f990b659
- oq41-kit2-on artemisinin b0fc99ca2dfc4f7a6b2f53f9928637ff708703c844f0f59fb1828b3ef21610d4
- oq41-kit2-off biotin 4327c54494f480fb91dc895b40f627ecd9544672f7ddb71f48d8f630e1a4dd0d
- oq41-kit2-on biotin 360ec1001255048a710c1ec2738fde2e723d45ca5b0e2533e4d3bb26da8046b9
- oq41-kit2-off irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq41-kit2-on irinotecan a476b21632ca9cbfa792e082ef21d647a512cbaba7c99f783381009746629d4b
- oq41-kit2-off urea_cycle 807505d3b5958559b383da824e4b463c1958cd180cb15fca34f980ef8de940ec
- oq41-kit2-on urea_cycle 4e7e2602821b185c85b64e3ab73fb7932fc4956cf769c67feb90c1ce5a49d813
