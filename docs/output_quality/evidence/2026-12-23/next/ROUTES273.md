# Job 273 part A: are the stored main routes right? (2026-12-27)
Labels are AI-made (one Opus), from records only. No code written, nothing outside this folder changed.
**Wrong: 0 of 12. Right 10, partly 2, unclear 0.** The line was 3 or more wrong, so part A does not stop part B.
Source: `run.main_route` in `C:/t/slimfetch/j264/out/old/<row>/pathway.json`. Route and steps are the same in the 12 source runs (compared by code).

| Row | Pathway, species | Label | Records | Reason |
|---|---|---|---|---|
| sc_p_9 | Valine, leucine and isoleucine degradation, human | partly | KEGG M00036, M00741, R01214, R07599, R07600, R02662, R02661, R04224, R05064, R05066, R00935; Reactome R-HSA-70895 | Valine to succinyl-CoA and leucine to acetoacetate are in order. Isoleucine, named in the title, is on neither route |
| sc_p_23 | Retinol metabolism, human | right | KEGG R02124, R02123, R02902; Reactome R-HSA-5362518, R-HSA-5362522; UniProt P16662 | Retinol, retinal, retinoate, glucuronide |
| sc_p_30 | Enterobactin biosynthesis, E. coli | right | RHEA:18985, 11112, 23824, 30571; UniProt P0AEJ2, P0ADI4, P15047, P10378, P11454 | Chorismate to enterobactin, whole |
| sc_p_35 | Trehalose biosynthesis, yeast | right | KEGG R00289, R00836, R02778; RHEA:23420; UniProt P32861, Q00764, P31688 | UDP-glucose, trehalose 6-phosphate, trehalose |
| sc_s_caffeine | Caffeine metabolism, human | right | KEGG R07939, R07943, R07942; Reactome R-HSA-76426 | Caffeine, paraxanthine, 1-methylxanthine, 1-methylurate |
| sc_s_catecholamine | Catecholamine biosynthesis, human | right | KEGG M00042; Reactome R-HSA-209823, 209924, 209891, 209903; UniProt P07101, P20711, P09172, P11086 | Tyrosine to adrenaline, whole |
| sc_s_choline | Choline biosynthesis, Arabidopsis | right | RHEA:45824, 13069, 20365, 25321, 25325, 10492; UniProt Q9MA74, O81024, Q9FR44 | Serine to choline by the phospho-base route, whole |
| sc_s_gibberellin | Gibberellin A12 biosynthesis, Arabidopsis | right | KEGG M00927 (8 of 8 steps, same order); UniProt Q38802, Q9SAK2, Q93ZB2, O23051 | Geranylgeranyl diphosphate to GA12, whole |
| j223_p08 | Kynurenine pathway, human | partly | KEGG M00038, M00912; Reactome R-HSA-71240 (71189, 71200, 71217); UniProt O15229, Q16719, P46952 | First four steps right and in order. It stops at 3-hydroxyanthranilate; the records go on (R02665, R-HSA-71218) |
| j224_b_dev24_104 | Fatty acid degradation, human | right | KEGG R01280, then M00087 (28 of 28 steps, same order); Reactome R-HSA-77286 | Palmitate to acetyl-CoA, whole |
| j224_b_fresh24_219 | L-fucose and L-rhamnose degradation, E. coli | right | RHEA:17233, 12376, 12933, 14277, 23160, 20117, 19689; UniProt P69922, P11553, P0AB87, P32170, P32171, P32169, P25553 | Both sugars to lactaldehyde, then lactate |
| 13 | CMP-Kdo biosynthesis, Arabidopsis | right | KEGG M00063; RHEA:23104, 14053, 11500, 23448; UniProt Q9M1T1, Q9AV97, Q9C920 | Ribulose 5-phosphate to CMP-Kdo, whole |

## Close calls. Judged as hard as possible, wrong would be 2, still under 3
- sc_s_caffeine: r5 is a lumped step with four products, 1-methylurate among them. KEGG has separate steps and makes 1-methylurate from 1-methylxanthine (R07942), which is r10. So 1-methylurate is made twice. Strict: wrong.
- j224_b_fresh24_219: r20 (L-rhamnose to L-rhamnopyranose) cites RHEA:25584, but that record is alpha to beta L-rhamnose. UniProt starts at the isomerase (P32170, step 1 of 3). Strict: wrong, for one step of the second route.
- sc_p_23, sc_s_caffeine: "metabolism" has side branches not on the route. If a route must hold every branch, both become partly. Reactome's retinoate pathway (R-HSA-5365859) ends in hydroxylation, not in the glucuronide.
- j224_b_dev24_104: the carnitine step (r9, R01923) is off the route. If it belongs, partly.
- j223_p08 and sc_p_9: if a missing end or a missing amino acid were let pass, both right. No change to wrong.

## For part B
- Two of the 12 routes are not a model's choice: sc_p_30 and sc_s_caffeine say `"from": "longest chain"`. The legend text "its order was chosen by a model" would be false there, and the brief wants no mark on a guessed longest chain.
- All 12 rows store a route. "10 of 12" and the t01, t03, t06 remarks in JOB.md are about the other 12 pathways of job 271 (`j271/see/list.txt`), not these.
- `out/overview.py` (`route_steps`) and `out/drawing.py` use only the first stored route. sc_p_9 then shows valine only, and fresh24_219 fucose only. Judged on that alone, fresh24_219 is partly; wrong stays 0.
- sc_s_catecholamine r4 lists fumarate as an input. KEGG R02535 and R-HSA-209891 do not. The order is not touched, but a mark on all end boxes would colour it.

## Not checked
- PlantCyc was not opened. The choline order and the Kdo phosphatase step (r9 of row 13) use the AraCyc notes in `pathway.json`; Rhea confirms the reactions, not the species.
- No reviewed Arabidopsis UniProt entry was found for EC 3.1.3.75 or EC 3.1.3.45.
- Human xanthine oxidase (UniProt P47989) lists no 1-methylxanthine reaction. That step stands on KEGG R07942 alone.
- KEGG: cache only, no request. The cache has no module for human valine degradation or for enterobactin; Reactome and UniProt were used there.
