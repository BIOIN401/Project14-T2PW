# Kit comparison: A=oq00c-off -> B=oq00c-a

oq00c-off: tree: C:/t/oq/OQ-00c | sha: 6422edbe8a74155431fe53dd6ad2f908187a8309
oq00c-a: tree: C:/t/oq/OQ-00c | sha: 6422edbe8a74155431fe53dd6ad2f908187a8309

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 57 -> 65 | 8 -> 8 | 3 | 9 |
| biotin | differs | 9 -> 9 | 18 -> 17 | 6 | 3 |
| irinotecan | byte-identical | 39 -> 39 | 14 -> 14 | 0 | 0 |
| urea_cycle | differs | 15 -> 23 | 21 -> 20 | 5 | 12 |

## artemisinin

Counts per check that moved: drawing_vs_sbml error 57 -> 65; invariants:unbalanced_step info 4 -> 2

Only in A (gone in B) (3):
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 25 participant references
- [info] invariants:unbalanced_step: reaction #2 'ADS-catalyzed conversion of FPP to AD': elements right minus left: {"H": -4, "O": -7, "P": -2} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #5 'DBR2-catalyzed reduction of AO to DHAO': elements right minus left: {"H": 2} (not anchored; no stoichiometry stated: counted as 1)

Only in B (new) (9):
- [error] drawing_vs_sbml: R3 (payload 2): product 'diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): product 'NADP+': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'H+': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'NADPH': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: molecule H+: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule NADP+: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule NADPH: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule diphosphate: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 29 participant references

score.json moved (4): completion.counts.equals: 2 -> 4; completion.counts.incomplete: 7 -> 0; completion.counts.not_anchored: 0 -> 5; totals.completion_ok: 2 -> 9

drawing.json moved (11): styles.auto.H: 680 -> 924; styles.auto.W: 2222 -> 2620; styles.auto.products: 12 -> 14; styles.auto.style_drawn: bands -> cell; styles.bands.H: 680 -> 752; styles.bands.products: 12 -> 14; styles.cell.H: 852 -> 924; styles.cell.W: 2603 -> 2620; styles.cell.products: 12 -> 14; styles.spine.H: 688 -> 760; styles.spine.products: 12 -> 14

stages.json moved (14): already_anchored: None -> 0; anchored_generic: None -> 0; anchored_specific: None -> 2; not_anchored: None -> 10; not_anchored_reasons.direction_not_evidenced: None -> 2; not_anchored_reasons.enzymes_disagree: None -> 1; not_anchored_reasons.no_candidate_record: None -> 3; not_anchored_reasons.no_fitting_record: None -> 3; not_anchored_reasons.several_fitting_records: None -> 1; note: anchoring off (OQ_RHEA_ANCHORING=0) -> ; on: False -> True; participants_added: None -> 4; reactions: None -> 12; rhea_answers: None -> 14


## biotin

Counts per check that moved: invariants:duplicate_step_main warning 2 -> 1; invariants:unbalanced_step info 5 -> 3

Only in A (gone in B) (6):
- [warning] invariants:duplicate_step_main: reactions: #4 'DTB to biotin (BioB)', #8 'BioB reaction' are the same main substrates and products (cofactors ignored) in the same place (cytoplasm): dethiobiotin -> glycogen
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 27 participant references
- [info] invariants:unbalanced_step: reaction #0 'pimelic acid to pimeloyl-CoA (BioW)': elements right minus left: {"C": 21, "H": 34, "N": 7, "O": 15, "P": 3, "S": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'DTB to biotin (BioB)': elements right minus left: {"C": -15, "H": -24, "N": -6, "O": -5} (not anchored; no stoichiometry stated: counted as 1)
- [warning] names: sbml species s_16_cytoplasm: species '7-keto-8-aminopelarogonic acid' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)
- [warning] names: sbml species s_17_cytoplasm: species 'dethibiotin' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)

Only in B (new) (3):
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 33 participant references
- [warning] names: sbml species s_22_cytoplasm: species '7-keto-8-aminopelarogonic acid' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)
- [warning] names: sbml species s_23_cytoplasm: species 'dethibiotin' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)

score.json moved (4): completion.counts.equals: 1 -> 2; completion.counts.incomplete: 5 -> 0; completion.counts.not_anchored: 0 -> 4; totals.completion_ok: 1 -> 6

drawing.json moved (16): styles.auto.H: 568 -> 816; styles.auto.W: 1483 -> 1669; styles.auto.backward_products: 0 -> 1; styles.auto.products: 6 -> 10; styles.auto.style_drawn: spine -> bands; styles.bands.W: 1575 -> 1669; styles.bands.backward_products: 0 -> 1; styles.bands.products: 6 -> 10; styles.cell.W: 1732 -> 1894; styles.cell.backward_products: 0 -> 1; styles.cell.crossings: 0 -> 1; styles.cell.products: 6 -> 10; styles.spine.W: 1483 -> 1562; styles.spine.backward_products: 0 -> 1; styles.spine.crossings: 0 -> 1; styles.spine.products: 6 -> 10

stages.json moved (12): already_anchored: None -> 0; anchored_generic: None -> 1; anchored_specific: None -> 1; not_anchored: None -> 7; not_anchored_reasons.direction_not_evidenced: None -> 2; not_anchored_reasons.no_candidate_record: None -> 3; not_anchored_reasons.no_fitting_record: None -> 2; note: anchoring off (OQ_RHEA_ANCHORING=0) -> ; on: False -> True; participants_added: None -> 6; reactions: None -> 9; rhea_answers: None -> 7


## irinotecan

Counts per check that moved: none

score.json moved (3): completion.counts.incomplete: 4 -> 0; completion.counts.not_anchored: 1 -> 5; totals.completion_ok: 4 -> 8

stages.json moved (10): already_anchored: None -> 0; anchored_generic: None -> 0; anchored_specific: None -> 0; not_anchored: None -> 8; not_anchored_reasons.no_fitting_record: None -> 8; note: anchoring off (OQ_RHEA_ANCHORING=0) -> ; on: False -> True; participants_added: None -> 0; reactions: None -> 8; rhea_answers: None -> 17


## urea_cycle

Counts per check that moved: invariants:duplicate_step error 3 -> 8; invariants:duplicate_step_main warning 5 -> 4; model_vs_drawing error 0 -> 3

Only in A (gone in B) (5):
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): carbamoyl phosphate + ornithine -> citrulline
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same place (cytosol (hepatocyte)): arginine -> ornithine + urea
- [warning] invariants:duplicate_step_main: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are the same main substrates and products (cofactors ignored) in the same place (mitochondrial matrix (hepatocyte)): Acetyl-CoA + glutamate -> N-Acetyl-L-glutamic acid
- [error] invariants:place_gap: molecule citrulline: used in 'cytosol' but made only in 'cytosol (hepatocyte)' and 'cytosol (macrophage)' and 'mitochondrial matrix (hepatocyte)' and 'mitochondrial matrix', and no transport brings it
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 87 participant references

Only in B (new) (12):
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are anchored to the same Rhea record RHEA:24292 in the same place (mitochondrial matrix (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): Acetyl-CoA + glutamate -> CoA + H+ + N-Acetyl-L-glutamic acid
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are anchored to the same Rhea record RHEA:19513 in the same place (mitochondrial matrix (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): carbamoyl phosphate + ornithine -> H+ + Pi + citrulline
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are anchored to the same Rhea record RHEA:20569 in the same place (cytosol (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same place (cytosol (hepatocyte)): Water + arginine -> ornithine + urea
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction', #15 'ARG1 reaction' are the same substrates and products in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (hepatocyte)): Water + argi
- [error] invariants:place_gap: molecule citrulline: used in 'cytosol' but made only in 'cytosol (hepatocyte)' and 'cytosol (macrophage)' and 'macrophage' and 'mitochondrial matrix (hepatocyte)' and 'mitochondrial matrix', and no transport brings it
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 122 participant references
- [error] model_vs_drawing: svg spine: selfcheck: core: enzyme 'glutamine synthetase' stands next to step R3, which it does not catalyse
- [error] model_vs_drawing: svg spine: selfcheck: full: enzyme 'glutamine synthetase' stands next to step R3, which it does not catalyse
- [error] model_vs_drawing: svg spine: selfcheck: full: line R22 sub compound:cmp_22 runs through 'arginine [compound]', which it does not end at

score.json moved (8): completion.counts.equals: 3 -> 10; completion.counts.incomplete: 5 -> 0; completion.counts.not_anchored: 0 -> 3; completion.counts.partial: 5 -> 0; stated.participants.found: 22 -> 23; stated.participants.recall_pct: 81.5 -> 85.2; totals.completion_ok: 3 -> 13; totals.stated_recall_pct: 36.8 -> 37.7

drawing.json moved (23): styles.auto.H: 1674 -> 2948; styles.auto.W: 4686 -> 2515; styles.auto.backward_products: 1 -> 3; styles.auto.crossings: 8 -> 15; styles.auto.duplicate_names: 19 -> 20; styles.auto.products: 37 -> 55; styles.auto.style_drawn: cell -> bands; styles.bands.H: 2776 -> 2948; styles.bands.W: 2430 -> 2515; styles.bands.backward_products: 1 -> 3; styles.bands.crossings: 9 -> 15; styles.bands.duplicate_names: 19 -> 20; styles.bands.products: 37 -> 55; styles.cell.W: 4686 -> 5124; styles.cell.backward_products: 1 -> 3; styles.cell.crossings: 8 -> 13; styles.cell.duplicate_names: 19 -> 20; styles.cell.products: 37 -> 55; styles.spine.W: 2715 -> 2717; styles.spine.backward_products: 2 -> 3; styles.spine.crossings: 34 -> 37; styles.spine.duplicate_names: 19 -> 20; styles.spine.products: 37 -> 55

stages.json moved (13): already_anchored: None -> 0; anchored_generic: None -> 0; anchored_specific: None -> 14; not_anchored: None -> 11; not_anchored_reasons.direction_not_evidenced: None -> 4; not_anchored_reasons.no_fitting_record: None -> 5; not_anchored_reasons.no_main_participant_on_a_side: None -> 1; not_anchored_reasons.several_fitting_records: None -> 1; note: anchoring off (OQ_RHEA_ANCHORING=0) -> ; on: False -> True; participants_added: None -> 35; reactions: None -> 25; rhea_answers: None -> 25


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.68), urea_cycle_bands (x0.82), urea_cycle_cell (x0.77), urea_cycle_spine (x0.93)

sha256 of every checks.json, A then B:
- oq00c-off artemisinin a17ccd934d59335ca8e59506fd0b3e7f3d25a2571750d97d6d013147e8cc4d71
- oq00c-a artemisinin 024c8a724ad8e9eef5f1bec4644c3c6be70487e3c3b5ab2065b9df8ac4784423
- oq00c-off biotin d234ffde8e91662c8f48a535aa393be82f4b64cc54e98c5087e2096692e5c2d5
- oq00c-a biotin 024d0841e6196228ac16a6968e236ccc49e1fc9601e81ca20355b8b3dc8ddf29
- oq00c-off irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq00c-a irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq00c-off urea_cycle 2d8a64b9dc8aeafbd1061f15b743d1f736af2c7992e974c85975fbd60eeece60
- oq00c-a urea_cycle c2f58ded01398e760f04adfaf0f49dd2260947ac9390e88ec353fa768275c971
