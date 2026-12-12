# Kit comparison: A=oq-base16 -> B=oq00c-off

oq-base16: tree: C:/t/oq/OQ-00a | sha: 5d3f1801a5e0f3f1d60baf9f5bf516c0eb6531eb
oq00c-off: tree: C:/t/oq/OQ-00c | sha: 6422edbe8a74155431fe53dd6ad2f908187a8309

| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |
|---|---|---|---|---|---|
| artemisinin | differs | 57 -> 57 | 8 -> 8 | 4 | 5 |
| biotin | differs | 9 -> 9 | 18 -> 18 | 5 | 6 |
| irinotecan | differs | 39 -> 39 | 14 -> 14 | 7 | 8 |
| urea_cycle | differs | 19 -> 15 | 23 -> 21 | 7 | 2 |

## artemisinin

Counts per check that moved: invariants:sbml_layout info 0 -> 1

Only in A (gone in B) (4):
- [info] invariants:unbalanced_step: reaction #10 'CYP71AV1 reaction': elements right minus left: {"H": -2, "O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #2 'ADS-catalyzed conversion of FPP to AD': elements right minus left: {"H": -4, "O": -7, "P": -2} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'AO oxidation to AA': elements right minus left: {"O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #5 'DBR2-catalyzed reduction of AO to DHAO': elements right minus left: {"H": 2} (no stoichiometry stated: counted as 1)

Only in B (new) (5):
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cytoplasm, c_nucleus
- [info] invariants:unbalanced_step: reaction #10 'CYP71AV1 reaction': elements right minus left: {"H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #2 'ADS-catalyzed conversion of FPP to AD': elements right minus left: {"H": -4, "O": -7, "P": -2} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'AO oxidation to AA': elements right minus left: {"O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #5 'DBR2-catalyzed reduction of AO to DHAO': elements right minus left: {"H": 2} (not anchored; no stoichiometry stated: counted as 1)

score.json moved (13): completion.counts.partial: 1 -> 0; provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: fd3f5a1ece8a9b4266b60353de067097846dfcd6f75eea9c6795f11cdea4cd6f -> c4bf165cb9c42b24bf5b38ba49af92a8e430acfdb06981d93fe2882bd07d9e21; reference_source.sha256_of: None -> the file with LF line ends; stated.enzymes.found: 9 -> 7; stated.enzymes.recall_pct: 75.0 -> 70.0; stated.enzymes.total: 12 -> 10; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.completion_steps: 11 -> 10; totals.stated_recall_pct: 76.0 -> 73.9

stages.json moved (6): cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; note: None -> anchoring off (OQ_RHEA_ANCHORING=0); on: None -> False; today: None -> 2026-12-01


## biotin

Counts per check that moved: invariants:sbml_layout info 0 -> 1

Only in A (gone in B) (5):
- [info] invariants:unbalanced_step: reaction #0 'pimelic acid to pimeloyl-CoA (BioW)': elements right minus left: {"C": 21, "H": 34, "N": 7, "O": 15, "P": 3, "S": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #3 'DAPA to DTB (BioD)': elements right minus left: {"C": 1, "H": -2, "O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'DTB to biotin (BioB)': elements right minus left: {"C": -15, "H": -24, "N": -6, "O": -5} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #7 'BioD reaction': elements right minus left: {"C": 1, "H": -2, "O": 1} (no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #8 'BioB reaction': elements right minus left: {"H": -2, "S": 1} (no stoichiometry stated: counted as 1)

Only in B (new) (6):
- [info] invariants:sbml_layout: sbml compartments: 1 compartments without a layout glyph: c_cell_membrane
- [info] invariants:unbalanced_step: reaction #0 'pimelic acid to pimeloyl-CoA (BioW)': elements right minus left: {"C": 21, "H": 34, "N": 7, "O": 15, "P": 3, "S": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #3 'DAPA to DTB (BioD)': elements right minus left: {"C": 1, "H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #4 'DTB to biotin (BioB)': elements right minus left: {"C": -15, "H": -24, "N": -6, "O": -5} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #7 'BioD reaction': elements right minus left: {"C": 1, "H": -2, "O": 1} (not anchored; no stoichiometry stated: counted as 1)
- [info] invariants:unbalanced_step: reaction #8 'BioB reaction': elements right minus left: {"H": -2, "S": 1} (not anchored; no stoichiometry stated: counted as 1)

score.json moved (11): provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: 14601668a66efa5261ba4769c22ffca9594ba6cfffe1f321ffd7042582c2150f -> c9e5ed1b5ec28eb3b3b784257927d0498e6279f4a978369358d932abb20e8364; reference_source.sha256_of: None -> the file with LF line ends; stated.places.recall_pct: 75.0 -> 100.0; stated.places.total: 4 -> 3; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.must_not_hits: 1 -> 0; totals.stated_recall_pct: 78.9 -> 83.3

drawing.json moved (6): styles.auto.H: 712 -> 568; styles.auto.crossings: 2 -> 0; styles.bands.crossings: 3 -> 0; styles.cell.crossings: 2 -> 0; styles.spine.H: 712 -> 568; styles.spine.crossings: 2 -> 0

stages.json moved (6): cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; note: None -> anchoring off (OQ_RHEA_ANCHORING=0); on: None -> False; today: None -> 2026-12-01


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

score.json moved (21): completion.counts.equals: 1 -> 3; completion.counts.incomplete: 6 -> 4; completion.counts.not_anchored: 0 -> 1; completion.counts.reference_problem: 2 -> 0; provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: 14e3889c42f72df26a421472b8f7f577cca3d6e2da83f05de3010963daa683df -> 08e3212b2923c1f286984402a6d87318386ef91f274e62f7cc242be70c45bcf8; reference_source.sha256_of: None -> the file with LF line ends; stated.places.found: 3 -> 2; stated.places.recall_pct: 42.9 -> 50.0; stated.places.total: 7 -> 4; stated.regulation.found: 4 -> 5; stated.regulation.total: 4 -> 5; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.completion_ok: 1 -> 4; totals.completion_steps: 7 -> 8; totals.reference_problems: 4 -> 0; totals.stated_recall_pct: 80.0 -> 87.0; totals.stated_wrong: 2 -> 1

drawing.json moved (11): styles.auto.H: 1350 -> 1662; styles.auto.W: 1110 -> 1162; styles.auto.crossings: 4 -> 7; styles.bands.H: 1610 -> 1844; styles.bands.W: 1028 -> 1080; styles.bands.crossings: 6 -> 18; styles.cell.H: 1716 -> 1950; styles.cell.crossings: 6 -> 17; styles.spine.H: 1350 -> 1662; styles.spine.W: 1110 -> 1162; styles.spine.crossings: 4 -> 7

stages.json moved (6): cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; note: None -> anchoring off (OQ_RHEA_ANCHORING=0); on: None -> False; today: None -> 2026-12-01


## urea_cycle

Counts per check that moved: drawing_vs_sbml error 3 -> 1; invariants:sbml_layout info 0 -> 1; model_vs_drawing error 2 -> 0; model_vs_drawing warning 15 -> 13

Only in A (gone in B) (7):
- [error] drawing_vs_sbml: R12 (payload 11): regulator 'SIRT5 complex' is a regulator in the SBML (r_12) but absent in the drawing
- [error] drawing_vs_sbml: R16 (payload 15): regulator 'galectin-12 complex' is a regulator in the SBML (r_16) but absent in the drawing
- [info] invariants:unbalanced_step: reaction #22 'soluble guanylate cyclase reaction': elements right minus left: {"H": -4, "O": -7, "P": -2} (no stoichiometry stated: counted as 1)
- [error] model_vs_drawing: reaction #11 'CPS1 reaction': activator 'SIRT5 complex' is stated on the step but is in no drawn step, no regulation link and no named not-drawn list
- [error] model_vs_drawing: reaction #15 'ARG1 reaction': inhibitor 'galectin-12 complex' is stated on the step but is in no drawn step, no regulation link and no named not-drawn list
- [warning] model_vs_drawing: drawing model: protein complex 'SIRT5 complex' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)
- [warning] model_vs_drawing: drawing model: protein complex 'galectin-12 complex' is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)

Only in B (new) (2):
- [info] invariants:sbml_layout: sbml compartments: 2 compartments without a layout glyph: c_cell, c_mitochondrial_matrix_hepatic_stellate_ce
- [info] invariants:unbalanced_step: reaction #22 'soluble guanylate cyclase reaction': elements right minus left: {"H": -4, "O": -7, "P": -2} (not anchored; no stoichiometry stated: counted as 1)

score.json moved (28): completion.counts.equals: 4 -> 3; completion.counts.incomplete: 4 -> 5; completion.counts.missing: 1 -> 5; completion.counts.wrong: 1 -> 0; provisional: scored against an unreviewed reference (OQ-00b) -> None; reference_source.folder: C:/t/vis-runs/scratch/oq/OQ-00a/reftree -> C:/t/oq/OQ-00c; reference_source.git_head: None -> 6422edbe8a74155431fe53dd6ad2f908187a8309; reference_source.sha256: e429313b59b61ec63654f06fbdabdfb517cfec80fcd22fe369daa4c72fc8d1aa -> d60e1346059fee02cbe4e6aee5db93ace8d31bfdc2c5ad119672d7dcd08ac823; reference_source.sha256_of: None -> the file with LF line ends; stated.enzymes.found: 11 -> 12; stated.enzymes.recall_pct: 84.6 -> 80.0; stated.enzymes.total: 13 -> 15; stated.participants.found: 21 -> 22; stated.participants.recall_pct: 91.3 -> 81.5; stated.participants.total: 23 -> 27; stated.places.found: 6 -> 7; stated.places.recall_pct: 35.3 -> 58.3; stated.places.total: 17 -> 12; stated.regulation.recall_pct: 5.0 -> 1.7; stated.regulation.total: 20 -> 60; stated.step_fit.found: None -> 0; stated.step_fit.total: None -> 0; totals.completion_ok: 4 -> 3; totals.completion_steps: 15 -> 18; totals.reference_problems: 5 -> 0; totals.stated_recall_pct: 53.4 -> 36.8; totals.stated_wrong: 4 -> 1; totals.wrongly_added: 3 -> 1

drawing.json moved (14): styles.auto.W: 4419 -> 4686; styles.auto.crossings: 6 -> 8; styles.auto.duplicate_names: 18 -> 19; styles.bands.W: 2339 -> 2430; styles.bands.crossings: 8 -> 9; styles.bands.duplicate_names: 18 -> 19; styles.cell.W: 4419 -> 4686; styles.cell.crossings: 6 -> 8; styles.cell.duplicate_names: 18 -> 19; styles.spine.H: 1880 -> 2080; styles.spine.W: 2488 -> 2715; styles.spine.backward_products: 3 -> 2; styles.spine.crossings: 38 -> 34; styles.spine.duplicate_names: 18 -> 19

stages.json moved (6): cache_files_after: None -> 635; cache_files_before: None -> 635; cache_folder: None -> C:/t/vis-runs/oqkit/rhea_cache; note: None -> anchoring off (OQ_RHEA_ANCHORING=0); on: None -> False; today: None -> 2026-12-01


## Pair images
pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: urea_cycle_auto (x0.80), urea_cycle_bands (x0.86), urea_cycle_cell (x0.80), urea_cycle_spine (x0.95)

sha256 of every checks.json, A then B:
- oq-base16 artemisinin 39aff7f6d869fd9841ae5cba557addeb7370c81ce4f8a32f4549b11dcbb195e9
- oq00c-off artemisinin a17ccd934d59335ca8e59506fd0b3e7f3d25a2571750d97d6d013147e8cc4d71
- oq-base16 biotin d6edbf2331a49d30794fe322a322ea12af45dc4c0d98e54c69adb8bb53274a57
- oq00c-off biotin d234ffde8e91662c8f48a535aa393be82f4b64cc54e98c5087e2096692e5c2d5
- oq-base16 irinotecan f0483ec8dc39fbccedf726ad53973af64a67379a29346cf6313dd5a36fea829d
- oq00c-off irinotecan 49749655a4052df5fec5c0a8dd94947001ced02ba6bdc1fdc61443db2a5155ff
- oq-base16 urea_cycle 0f759d0db3e4cb5609446daf052f1d2b49db4e25cd2a38afa680fc8d1e7ef5f9
- oq00c-off urea_cycle 2d8a64b9dc8aeafbd1061f15b743d1f736af2c7992e974c85975fbd60eeece60
