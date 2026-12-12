# Kit comparison: A=oq00c-g -> B=oq00c-h

oq00c-g: tree: C:/t/oq/OQ-00c | sha: 97ce31250ebce7afcb53daaddb64f5a12282dc9a
oq00c-h: tree: C:/t/oq/OQ-00c | sha: 75a735cd81c0e151017a0225a28d4d6c4b91d38a

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 65 -> 65 | 8 -> 0 | 26 | 19 |
| biotin | differs | 9 -> 9 | 17 -> 12 | 7 | 3 |
| irinotecan | differs | 39 -> 35 | 14 -> 14 | 4 | 0 |
| urea_cycle | differs | 23 -> 23 | 20 -> 11 | 9 | 1 |

## artemisinin

Counts per check that moved: invariants:stoichiometry_not_stated info 0 -> 1; invariants:stoichiometry_not_stated warning 1 -> 0; model_vs_drawing warning 7 -> 0

Only in A (gone in B) (26):
- [error] drawing_vs_sbml: R10 (payload 9): catalyst 'FPS complex': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'unspecified location'
- [error] drawing_vs_sbml: R11 (payload 10): catalyst 'CYP71AV1 complex': the drawing places it in 'glandular trichomes', the SBML (r_11) in 'unspecified location'
- [error] drawing_vs_sbml: R12 (payload 11): catalyst 'ADH1 complex': the drawing places it in 'glandular trichomes', the SBML (r_12) in 'unspecified location'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'ADS complex': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R4 (payload 3): catalyst 'CYP71AV1 complex': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'ALDH1 complex': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'CYP71AV1 complex': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'DBR2 complex': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'ALDH1 complex': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'unspecified location'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'ADH1 complex': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'unspecified location'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'CYP71AV1 complex': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'unspecified location'
- [error] drawing_vs_sbml: molecule ADH1 complex: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule ADS complex: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule ALDH1 complex: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule CYP71AV1 complex: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule DBR2 complex: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule FPS complex: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cytoplasm, c_nucleus
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 29 participant references
- [warning] model_vs_drawing: drawing model: protein 'ADH1' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'ADS' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'ALDH1' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'CYP71AV1' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'DBR2' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'FPS' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'Unknown' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)

Only in B (new) (19):
- [error] drawing_vs_sbml: R10 (payload 9): catalyst 'FPS': the drawing places it in 'glandular trichomes', the SBML (r_10) in 'cytoplasm'
- [error] drawing_vs_sbml: R11 (payload 10): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_11) in 'cell'
- [error] drawing_vs_sbml: R12 (payload 11): catalyst 'ADH1': the drawing places it in 'glandular trichomes', the SBML (r_12) in 'cytoplasm'
- [error] drawing_vs_sbml: R3 (payload 2): catalyst 'ADS': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'cell'
- [error] drawing_vs_sbml: R4 (payload 3): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_4) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'ALDH1': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R5 (payload 4): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_5) in 'cell'
- [error] drawing_vs_sbml: R6 (payload 5): catalyst 'DBR2': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'cell'
- [error] drawing_vs_sbml: R7 (payload 6): catalyst 'ALDH1': the drawing places it in 'glandular trichomes', the SBML (r_7) in 'cell'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'ADH1': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'cytoplasm'
- [error] drawing_vs_sbml: R8 (payload 7): catalyst 'CYP71AV1': the drawing places it in 'glandular trichomes', the SBML (r_8) in 'cell'
- [error] drawing_vs_sbml: molecule ADH1: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cytoplasm'
- [error] drawing_vs_sbml: molecule ADS: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule ALDH1: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule CYP71AV1: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule DBR2: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cell'
- [error] drawing_vs_sbml: molecule FPS: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'cytoplasm'
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_nucleus
- [info] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 8 of 29 participant references

score.json moved (1): reference_source.git_head: 97ce31250ebce7afcb53daaddb64f5a12282dc9a -> 75a735cd81c0e151017a0225a28d4d6c4b91d38a

drawing.json moved (9): styles.auto.H: 924 -> 776; styles.auto.W: 2620 -> 2180; styles.auto.style_drawn: cell -> bands; styles.bands.H: 752 -> 776; styles.bands.W: 2222 -> 2180; styles.cell.H: 924 -> 948; styles.cell.W: 2620 -> 2434; styles.spine.H: 760 -> 784; styles.spine.W: 2078 -> 2036


## biotin

Counts per check that moved: invariants:stoichiometry_not_stated info 0 -> 1; invariants:stoichiometry_not_stated warning 1 -> 0; model_vs_drawing warning 4 -> 0

Only in A (gone in B) (7):
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 33 participant references
- [warning] model_vs_drawing: drawing model: protein 'BioA' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'BioB' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'BioW' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'Unknown' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] names: sbml species s_22_cytoplasm: species '7-keto-8-aminopelarogonic acid' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)
- [warning] names: sbml species s_23_cytoplasm: species 'dethibiotin' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)

Only in B (new) (3):
- [info] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 11 of 33 participant references
- [warning] names: sbml species s_19_cytoplasm: species '7-keto-8-aminopelarogonic acid' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)
- [warning] names: sbml species s_20_cytoplasm: species 'dethibiotin' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)

score.json moved (1): reference_source.git_head: 97ce31250ebce7afcb53daaddb64f5a12282dc9a -> 75a735cd81c0e151017a0225a28d4d6c4b91d38a

drawing.json moved (9): styles.auto.H: 816 -> 840; styles.auto.W: 1669 -> 1636; styles.bands.H: 816 -> 840; styles.bands.W: 1669 -> 1636; styles.cell.H: 944 -> 968; styles.cell.W: 1894 -> 1803; styles.spine.H: 568 -> 592; styles.spine.W: 1562 -> 1499; styles.spine.crossings: 1 -> 2


## irinotecan

Counts per check that moved: drawing_vs_sbml error 36 -> 32

Only in A (gone in B) (4):
- [error] drawing_vs_sbml: molecule ketoconazole: drawn in 'liver' but has no SBML species
- [error] drawing_vs_sbml: molecule lopinavir: drawn in 'liver' but has no SBML species
- [error] drawing_vs_sbml: molecule ritonavir: drawn in 'liver' but has no SBML species
- [error] drawing_vs_sbml: molecule sorafenib: drawn in 'liver' but has no SBML species

score.json moved (1): reference_source.git_head: 97ce31250ebce7afcb53daaddb64f5a12282dc9a -> 75a735cd81c0e151017a0225a28d4d6c4b91d38a


## urea_cycle

Counts per check that moved: invariants:stoichiometry_not_stated info 0 -> 1; invariants:stoichiometry_not_stated warning 1 -> 0; model_vs_drawing warning 13 -> 5

Only in A (gone in B) (9):
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 122 participant references
- [warning] model_vs_drawing: drawing model: protein 'ARG2' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'NAGS' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'SIRT5' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'Unknown' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'eNOS' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'galectin-12' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'glutamate dehydrogenase 2' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein 'iNOS' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)

Only in B (new) (1):
- [info] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 76 of 122 participant references

score.json moved (1): reference_source.git_head: 97ce31250ebce7afcb53daaddb64f5a12282dc9a -> 75a735cd81c0e151017a0225a28d4d6c4b91d38a

drawing.json moved (7): styles.auto.W: 2515 -> 2448; styles.auto.crossings: 15 -> 9; styles.bands.W: 2515 -> 2448; styles.bands.crossings: 15 -> 9; styles.cell.W: 5124 -> 5143; styles.spine.W: 2717 -> 2660; styles.spine.crossings: 37 -> 38


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.82), urea_cycle_bands (x0.82), urea_cycle_cell (x0.75), urea_cycle_spine (x0.94)

sha256 of every checks.json, A then B:
- oq00c-g artemisinin 024c8a724ad8e9eef5f1bec4644c3c6be70487e3c3b5ab2065b9df8ac4784423
- oq00c-h artemisinin c4e768af18bacd585d5c0750920ece2c2e98da6af511ea343a89d69bc9cd48ac
- oq00c-g biotin 024d0841e6196228ac16a6968e236ccc49e1fc9601e81ca20355b8b3dc8ddf29
- oq00c-h biotin 9ec032a10010436755ceec8dab68670f3f1e3f83dacbd9efa5a6081d819f7195
- oq00c-g irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq00c-h irinotecan 5f8aee7a9f7c71a7291ad7ea4dfa998ed6f74309af0e5563d78dc4666626ec22
- oq00c-g urea_cycle c2f58ded01398e760f04adfaf0f49dd2260947ac9390e88ec353fa768275c971
- oq00c-h urea_cycle 986e7d3ab5627363c68e00a6889da87c29db8e1a00088c854af2b0b9c840ab4c
