# Kit comparison: A=oq-base16 -> B=oq00c-a

oq-base16: tree: C:/t/oq/OQ-00a | sha: 5d3f1801a5e0f3f1d60baf9f5bf516c0eb6531eb
oq00c-a: tree: C:/t/oq/OQ-00c | sha: 6422edbe8a74155431fe53dd6ad2f908187a8309

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 57 -> 65 | 8 -> 8 | 5 | 12 |
| biotin | differs | 9 -> 9 | 18 -> 17 | 9 | 7 |
| irinotecan | differs | 39 -> 39 | 14 -> 14 | 7 | 8 |
| urea_cycle | differs | 19 -> 23 | 23 -> 20 | 12 | 14 |

## artemisinin

Counts per check that moved: drawing_vs_sbml error 57 -> 65; invariants:sbml_layout info 0 -> 1; invariants:unbalanced_step info 4 -> 2

Only in A (gone in B) (5):
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 25 participant references
- [info] invariants:unbalanced_step: reaction #10 'CYP71AV1 reaction': elements right minus left: {"H": -2, "O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #2 'ADS-catalyzed conversion of FPP to AD': elements right minus left: {"H": -4, "O": -7, "P": -2} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'AO oxidation to AA': elements right minus left: {"O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #5 'DBR2-catalyzed reduction of AO to DHAO': elements right minus left: {"H": 2} (no stoichiometry stated: counted as 1)

Only in B (new) (12):
- [error] drawing_vs_sbml: R3 (payload 2): product 'diphosphate': the drawing places it in 'glandular trichomes', the SBML (r_3) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): product 'NADP+': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'H+': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: R6 (payload 5): substrate 'NADPH': the drawing places it in 'glandular trichomes', the SBML (r_6) in 'unspecified location'
- [error] drawing_vs_sbml: molecule H+: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule NADP+: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule NADPH: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [error] drawing_vs_sbml: molecule diphosphate: the drawing shows it in 'glandular trichomes'; the SBML has 1 species of it, in 'unspecified location'
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cytoplasm, c_nucleus
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 29 participant references
- [info] invariants:unbalanced_step: reaction #10 'CYP71AV1 reaction': elements right minus left: {"H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'AO oxidation to AA': elements right minus left: {"O": 1} (not anchored; no stoichiometry stated: counted as 1)

score.json moved (17): completion.counts.equals: 2 -> 4; completion.counts.incomplete: 7 -> 0; completion.counts.not_anchored: 0 -> 5; completion.counts.partial: 1 -> 0; provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: fd3f5a1ece8a9b4266b60353de067097846dfcd6f75eea9c6795f11cdea4cd6f -> c4bf165cb9c42b24bf5b38ba49af92a8e430acfdb06981d93fe2882bd07d9e21; reference_source.sha256_of: None -> the file with LF line ends; stated.enzymes.found: 9 -> 7; stated.enzymes.recall_pct: 75.0 -> 70.0; stated.enzymes.total: 12 -> 10; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.completion_ok: 2 -> 9; totals.completion_steps: 11 -> 10; totals.stated_recall_pct: 76.0 -> 73.9

drawing.json moved (11): styles.auto.H: 680 -> 924; styles.auto.W: 2222 -> 2620; styles.auto.products: 12 -> 14; styles.auto.style_drawn: bands -> cell; styles.bands.H: 680 -> 752; styles.bands.products: 12 -> 14; styles.cell.H: 852 -> 924; styles.cell.W: 2603 -> 2620; styles.cell.products: 12 -> 14; styles.spine.H: 688 -> 760; styles.spine.products: 12 -> 14

stages.json moved (18): already_anchored: None -> 0; anchored_generic: None -> 0; anchored_specific: None -> 2; cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; not_anchored: None -> 10; not_anchored_reasons.direction_not_evidenced: None -> 2; not_anchored_reasons.enzymes_disagree: None -> 1; not_anchored_reasons.no_candidate_record: None -> 3; not_anchored_reasons.no_fitting_record: None -> 3; not_anchored_reasons.several_fitting_records: None -> 1; note: None -> ; on: None -> True; participants_added: None -> 4; reactions: None -> 12; rhea_answers: None -> 14; today: None -> 2026-12-01


## biotin

Counts per check that moved: invariants:duplicate_step_main warning 2 -> 1; invariants:sbml_layout info 0 -> 1; invariants:unbalanced_step info 5 -> 3

Only in A (gone in B) (9):
- [warning] invariants:duplicate_step_main: reactions: #4 'DTB to biotin (BioB)', #8 'BioB reaction' are the same main substrates and products (cofactors ignored) in the same place (cytoplasm): dethiobiotin -> glycogen
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 27 participant references
- [info] invariants:unbalanced_step: reaction #0 'pimelic acid to pimeloyl-CoA (BioW)': elements right minus left: {"C": 21, "H": 34, "N": 7, "O": 15, "P": 3, "S": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #3 'DAPA to DTB (BioD)': elements right minus left: {"C": 1, "H": -2, "O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'DTB to biotin (BioB)': elements right minus left: {"C": -15, "H": -24, "N": -6, "O": -5} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #7 'BioD reaction': elements right minus left: {"C": 1, "H": -2, "O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #8 'BioB reaction': elements right minus left: {"H": -2, "S": 1} (no stoichiometry stated: counted as 1)
- [warning] names: sbml species s_16_cytoplasm: species '7-keto-8-aminopelarogonic acid' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)
- [warning] names: sbml species s_17_cytoplasm: species 'dethibiotin' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)

Only in B (new) (7):
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_cell_membrane
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 33 participant references
- [info] invariants:unbalanced_step: reaction #3 'DAPA to DTB (BioD)': elements right minus left: {"C": 1, "H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #7 'BioD reaction': elements right minus left: {"C": 1, "H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #8 'BioB reaction': elements right minus left: {"H": -2, "S": 1} (not anchored; no stoichiometry stated: counted as 1)
- [warning] names: sbml species s_22_cytoplasm: species '7-keto-8-aminopelarogonic acid' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)
- [warning] names: sbml species s_23_cytoplasm: species 'dethibiotin' (cytoplasm) is not the name of any entity row (a step names it, nothing declares it)

score.json moved (15): completion.counts.equals: 1 -> 2; completion.counts.incomplete: 5 -> 0; completion.counts.not_anchored: 0 -> 4; provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: 14601668a66efa5261ba4769c22ffca9594ba6cfffe1f321ffd7042582c2150f -> c9e5ed1b5ec28eb3b3b784257927d0498e6279f4a978369358d932abb20e8364; reference_source.sha256_of: None -> the file with LF line ends; stated.places.recall_pct: 75.0 -> 100.0; stated.places.total: 4 -> 3; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.completion_ok: 1 -> 6; totals.must_not_hits: 1 -> 0; totals.stated_recall_pct: 78.9 -> 83.3

drawing.json moved (19): styles.auto.H: 712 -> 816; styles.auto.W: 1483 -> 1669; styles.auto.backward_products: 0 -> 1; styles.auto.crossings: 2 -> 0; styles.auto.products: 6 -> 10; styles.auto.style_drawn: spine -> bands; styles.bands.W: 1575 -> 1669; styles.bands.backward_products: 0 -> 1; styles.bands.crossings: 3 -> 0; styles.bands.products: 6 -> 10; styles.cell.W: 1732 -> 1894; styles.cell.backward_products: 0 -> 1; styles.cell.crossings: 2 -> 1; styles.cell.products: 6 -> 10; styles.spine.H: 712 -> 568; styles.spine.W: 1483 -> 1562; styles.spine.backward_products: 0 -> 1; styles.spine.crossings: 2 -> 1; styles.spine.products: 6 -> 10

stages.json moved (16): already_anchored: None -> 0; anchored_generic: None -> 1; anchored_specific: None -> 1; cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; not_anchored: None -> 7; not_anchored_reasons.direction_not_evidenced: None -> 2; not_anchored_reasons.no_candidate_record: None -> 3; not_anchored_reasons.no_fitting_record: None -> 2; note: None -> ; on: None -> True; participants_added: None -> 6; reactions: None -> 9; rhea_answers: None -> 7; today: None -> 2026-12-01


## irinotecan

Counts per check that moved: invariants:sbml_layout info 0 -> 1

Only in A (gone in B) (7):
- [info] invariants:unbalanced_step: reaction #0 'CPT-11 activation to SN-38': elements right minus left: {"C": -11, "H": -18, "N": -2, "O": -1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #1 'SN-38 glucuronidation': elements right minus left: {"C": 6, "H": 8, "O": 6} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #2 'CYP3A4-mediated oxidation of irinotecan to APC': elements right minus left: {"C": -25, "H": -17, "N": -1, "O": -6} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #3 'CYP3A5-mediated oxidation of irinotecan to APC': elements right minus left: {"C": -25, "H": -17, "N": -1, "O": -6} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'SN-38G deconjugation by GUS': elements right minus left: {"C": -6, "H": -8, "O": -6} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #6 'CPT-11 oxidation to NPC': elements right minus left: {"C": -5, "H": -8} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #7 'CES2-mediated conversion of irinotecan to SN-38': elements right minus left: {"C": -11, "H": -18, "N": -2, "O": -1} (no stoichiometry stated: counted as 1)

Only in B (new) (8):
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_intestine
- [info] invariants:unbalanced_step: reaction #0 'CPT-11 activation to SN-38': elements right minus left: {"C": -11, "H": -18, "N": -2, "O": -1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #1 'SN-38 glucuronidation': elements right minus left: {"C": 6, "H": 8, "O": 6} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #2 'CYP3A4-mediated oxidation of irinotecan to APC': elements right minus left: {"C": -25, "H": -17, "N": -1, "O": -6} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #3 'CYP3A5-mediated oxidation of irinotecan to APC': elements right minus left: {"C": -25, "H": -17, "N": -1, "O": -6} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'SN-38G deconjugation by GUS': elements right minus left: {"C": -6, "H": -8, "O": -6} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #6 'CPT-11 oxidation to NPC': elements right minus left: {"C": -5, "H": -8} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #7 'CES2-mediated conversion of irinotecan to SN-38': elements right minus left: {"C": -11, "H": -18, "N": -2, "O": -1} (not anchored; no stoichiometry stated: counted as 1)

score.json moved (21): completion.counts.equals: 1 -> 3; completion.counts.incomplete: 6 -> 0; completion.counts.not_anchored: 0 -> 5; completion.counts.reference_problem: 2 -> 0; provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: 14e3889c42f72df26a421472b8f7f577cca3d6e2da83f05de3010963daa683df -> 08e3212b2923c1f286984402a6d87318386ef91f274e62f7cc242be70c45bcf8; reference_source.sha256_of: None -> the file with LF line ends; stated.places.found: 3 -> 2; stated.places.recall_pct: 42.9 -> 50.0; stated.places.total: 7 -> 4; stated.regulation.found: 4 -> 5; stated.regulation.total: 4 -> 5; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.completion_ok: 1 -> 8; totals.completion_steps: 7 -> 8; totals.reference_problems: 4 -> 0; totals.stated_recall_pct: 80.0 -> 87.0; totals.stated_wrong: 2 -> 1

drawing.json moved (11): styles.auto.H: 1350 -> 1662; styles.auto.W: 1110 -> 1162; styles.auto.crossings: 4 -> 7; styles.bands.H: 1610 -> 1844; styles.bands.W: 1028 -> 1080; styles.bands.crossings: 6 -> 18; styles.cell.H: 1716 -> 1950; styles.cell.crossings: 6 -> 17; styles.spine.H: 1350 -> 1662; styles.spine.W: 1110 -> 1162; styles.spine.crossings: 4 -> 7

stages.json moved (14): already_anchored: None -> 0; anchored_generic: None -> 0; anchored_specific: None -> 0; cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; not_anchored: None -> 8; not_anchored_reasons.no_fitting_record: None -> 8; note: None -> ; on: None -> True; participants_added: None -> 0; reactions: None -> 8; rhea_answers: None -> 17; today: None -> 2026-12-01


## urea_cycle

Counts per check that moved: drawing_vs_sbml error 3 -> 1; invariants:duplicate_step error 3 -> 8; invariants:duplicate_step_main warning 5 -> 4; invariants:sbml_layout info 0 -> 1; model_vs_drawing error 2 -> 3; model_vs_drawing warning 15 -> 13

Only in A (gone in B) (12):
- [error] drawing_vs_sbml: R12 (payload 11): regulator 'SIRT5 complex' is a regulator in the SBML (r_12) but absent in the drawing
- [error] drawing_vs_sbml: R16 (payload 15): regulator 'galectin-12 complex' is a regulator in the SBML (r_16) but absent in the drawing
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): carbamoyl phosphate + ornithine -> citrulline
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same place (cytosol (hepatocyte)): arginine -> ornithine + urea
- [warning] invariants:duplicate_step_main: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are the same main substrates and products (cofactors ignored) in the same place (mitochondrial matrix (hepatocyte)): Acetyl-CoA + glutamate -> N-Acetyl-L-glutamic acid
- [error] invariants:place_gap: molecule citrulline: used in 'cytosol' but made only in 'cytosol (hepatocyte)' and 'cytosol (macrophage)' and 'mitochondrial matrix (hepatocyte)' and 'mitochondrial matrix', and no transport brings it
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 87 participant references
- [info] invariants:unbalanced_step: reaction #22 'soluble guanylate cyclase reaction': elements right minus left: {"H": -4, "O": -7, "P": -2} (no stoichiometry stated: counted as 1)
- [error] model_vs_drawing: reaction #11 'CPS1 reaction': activator 'SIRT5 complex' is stated on the step but is in no drawn step, no regulation link and no named not-drawn list
- [error] model_vs_drawing: reaction #15 'ARG1 reaction': inhibitor 'galectin-12 complex' is stated on the step but is in no drawn step, no regulation link and no named not-drawn list
- [warning] model_vs_drawing: drawing model: protein complex 'SIRT5 complex' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein complex 'galectin-12 complex' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)

Only in B (new) (14):
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are anchored to the same Rhea record RHEA:24292 in the same place (mitochondrial matrix (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #0 'NAGS reaction', #6 'NAGS reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): Acetyl-CoA + glutamate -> CoA + H+ + N-Acetyl-L-glutamic acid
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are anchored to the same Rhea record RHEA:19513 in the same place (mitochondrial matrix (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #2 'OTC reaction', #8 'OTC reaction' are the same substrates and products in the same place (mitochondrial matrix (hepatocyte)): carbamoyl phosphate + ornithine -> H+ + Pi + citrulline
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are anchored to the same Rhea record RHEA:20569 in the same place (cytosol (hepatocyte)): one record, one step per place
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction' are the same substrates and products in the same place (cytosol (hepatocyte)): Water + arginine -> ornithine + urea
- [error] invariants:duplicate_step: reactions: #5 'ARG1 reaction', #10 'ARG1 reaction', #15 'ARG1 reaction' are the same substrates and products in the same subcellular place, where one state names a cell type and another does not (cytosol / cytosol (hepatocyte)): Water + argi
- [error] invariants:place_gap: molecule citrulline: used in 'cytosol' but made only in 'cytosol (hepatocyte)' and 'cytosol (macrophage)' and 'macrophage' and 'mitochondrial matrix (hepatocyte)' and 'mitochondrial matrix', and no transport brings it
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cell, c_mitochondrial_matrix_hepatic_stellate_ce
- [warning] invariants:stoichiometry_not_stated: sbml: stoichiometry is stated for 0 of 122 participant references
- [info] invariants:unbalanced_step: reaction #22 'soluble guanylate cyclase reaction': elements right minus left: {"H": -4, "O": -7, "P": -2} (not anchored; no stoichiometry stated: counted as 1)
- [error] model_vs_drawing: svg spine: selfcheck: core: enzyme 'glutamine synthetase' stands next to step R3, which it does not catalyse
- [error] model_vs_drawing: svg spine: selfcheck: full: enzyme 'glutamine synthetase' stands next to step R3, which it does not catalyse
- [error] model_vs_drawing: svg spine: selfcheck: full: line R22 sub compound:cmp_22 runs through 'arginine [compound]', which it does not end at

score.json moved (30): completion.counts.equals: 4 -> 10; completion.counts.incomplete: 4 -> 0; completion.counts.missing: 1 -> 5; completion.counts.not_anchored: 0 -> 3; completion.counts.partial: 5 -> 0; completion.counts.wrong: 1 -> 0; provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: e429313b59b61ec63654f06fbdabdfb517cfec80fcd22fe369daa4c72fc8d1aa -> d60e1346059fee02cbe4e6aee5db93ace8d31bfdc2c5ad119672d7dcd08ac823; reference_source.sha256_of: None -> the file with LF line ends; stated.enzymes.found: 11 -> 12; stated.enzymes.recall_pct: 84.6 -> 80.0; stated.enzymes.total: 13 -> 15; stated.participants.found: 21 -> 23; stated.participants.recall_pct: 91.3 -> 85.2; stated.participants.total: 23 -> 27; stated.places.found: 6 -> 7; stated.places.recall_pct: 35.3 -> 58.3; stated.places.total: 17 -> 12; stated.regulation.recall_pct: 5.0 -> 1.7; stated.regulation.total: 20 -> 60; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.completion_ok: 4 -> 13; totals.completion_steps: 15 -> 18; totals.reference_problems: 5 -> 0; totals.stated_recall_pct: 53.4 -> 37.7; totals.stated_wrong: 4 -> 1; totals.wrongly_added: 3 -> 1

drawing.json moved (23): styles.auto.H: 1674 -> 2948; styles.auto.W: 4419 -> 2515; styles.auto.backward_products: 1 -> 3; styles.auto.crossings: 6 -> 15; styles.auto.duplicate_names: 18 -> 20; styles.auto.products: 37 -> 55; styles.auto.style_drawn: cell -> bands; styles.bands.H: 2776 -> 2948; styles.bands.W: 2339 -> 2515; styles.bands.backward_products: 1 -> 3; styles.bands.crossings: 8 -> 15; styles.bands.duplicate_names: 18 -> 20; styles.bands.products: 37 -> 55; styles.cell.W: 4419 -> 5124; styles.cell.backward_products: 1 -> 3; styles.cell.crossings: 6 -> 13; styles.cell.duplicate_names: 18 -> 20; styles.cell.products: 37 -> 55; styles.spine.H: 1880 -> 2080; styles.spine.W: 2488 -> 2717; styles.spine.crossings: 38 -> 37; styles.spine.duplicate_names: 18 -> 20; styles.spine.products: 37 -> 55

stages.json moved (17): already_anchored: None -> 0; anchored_generic: None -> 0; anchored_specific: None -> 14; cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; not_anchored: None -> 11; not_anchored_reasons.direction_not_evidenced: None -> 4; not_anchored_reasons.no_fitting_record: None -> 5; not_anchored_reasons.no_main_participant_on_a_side: None -> 1; not_anchored_reasons.several_fitting_records: None -> 1; note: None -> ; on: None -> True; participants_added: None -> 35; reactions: None -> 25; rhea_answers: None -> 25; today: None -> 2026-12-01


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.69), urea_cycle_bands (x0.83), urea_cycle_cell (x0.78), urea_cycle_spine (x0.95)

sha256 of every checks.json, A then B:
- oq-base16 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq00c-a artemisinin 024c8a724ad8e9eef5f1bec4644c3c6be70487e3c3b5ab2065b9df8ac4784423
- oq-base16 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq00c-a biotin 024d0841e6196228ac16a6968e236ccc49e1fc9601e81ca20355b8b3dc8ddf29
- oq-base16 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq00c-a irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq-base16 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
- oq00c-a urea_cycle c2f58ded01398e760f04adfaf0f49dd2260947ac9390e88ec353fa768275c971
