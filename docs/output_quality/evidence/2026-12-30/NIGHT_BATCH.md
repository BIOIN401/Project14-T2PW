# Overnight batch, 2026-12-30: 84 unused names, code `90e629d0`

All names from the CSV after row 251 that are not marked "not in Arabidopsis" and were never run before, in CSV order. One run each, Arabidopsis thaliana, 40 searches, own model cache. Counts by script only: nobody, human or AI, judged whether a step is right. Not looked into: why a pathway is thin. Not to be tuned on.

| Count | Pathways of 84 |
|---|---|
| Ran to the end | 84, no crash, 0 surviving processes |
| Status ok / abstract only / failed | 37 / 33 / 14. All 14 failed ones found no paper |
| At least one confirmed step | 60 |
| A confirmed step makes the title molecule | 35 yes, 16 no, 33 cannot tell (14 of them the failed ones) |
| Confirmed steps in one piece | 46; two or more pieces 14 |
| Title molecule made, one piece, no repeat the same way round | 26 |
| No paper used | 44, the 14 failed ones among them |
| A confirmed step repeated the same way round | 3 (4 steps) |
| The same main molecules in both directions, each confirmed | 8 (9 pairs) |
| A confirmed step with no place | 39 (91 steps) |

Steps: 451 confirmed, 499 faded. Cost: $0.570, limit $1.50. The first five names pointed to $0.33 for all, so that forecast was too low.

**Confirmed steps drawn in both directions.** The repeat count does not see these. In 4 of the 9 pairs both steps carry the same Rhea id, so one reaction is counted twice (h_393, h_411 twice, h_412). The other 5 may be two real reactions and were not checked. ERRORS row A225.

"Cannot tell" means that no molecule in the file has the title's name.

| Row | Pathway | Status | Confirmed | Faded | Title molecule made | Pieces | Repeats | No place | Papers | Cost $ |
|---|---|---|---|---|---|---|---|---|---|---|
| h_253 | Dethiobiotin biosynthesis | abstract_only | 5 | 1 | yes | 1 | 0 | 2 | 3 | 0.0079 |
| h_276 | orotidine-5'-phosphate biosynthesis | ok | 2 | 0 | yes | 1 | 0 | 2 | 0 | 0.0022 |
| h_279 | 4-methyl-5-(β-hydroxyethyl)thiazole biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0035 |
| h_280 | 4-methyl-5-(2-phosphonooxyethyl)thiazole biosynthesis | ok | 1 | 0 | cannot tell | 1 | 0 | 1 | 0 | 0.0023 |
| h_282 | Polyethylene glycol biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0034 |
| h_283 | 2-Aminoacrylic acid biosynthesis | ok | 0 | 1 | cannot tell | 0 | 0 | 0 | 0 | 0.0028 |
| h_286 | 2,3,4,5-tetrahydrodipicolinate biosynthesis | ok | 7 | 1 | yes | 1 | 0 | 1 | 0 | 0.0015 |
| h_288 | 3-methyl-2-oxopentanoate biosynthesis | abstract_only | 11 | 5 | yes | 1 | 0 | 0 | 1 | 0.0028 |
| h_289 | 4-hydroxymandelonitrile biosynthesis | ok | 0 | 1 | no | 0 | 0 | 0 | 0 | 0.0022 |
| h_291 | 2,5-diamino-6-(5-phospho-D-ribosylamino)pyrimidin-4(3H)-one biosynthesis | ok | 10 | 0 | yes | 1 | 0 | 3 | 0 | 0.0015 |
| h_296 | 5,10-methenyltetrahydrofolate biosynthesis | abstract_only | 14 | 5 | yes | 1 | 0 | 3 | 3 | 0.0062 |
| h_297 | 5-methyl-tetrahydrofolate biosynthesis | ok | 10 | 2 | cannot tell | 1 | 0 | 2 | 0 | 0.0031 |
| h_298 | 7,8-diaminopelargonate biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0032 |
| h_299 | acetone cyanohydrin biosynthesis | abstract_only | 0 | 7 | no | 0 | 0 | 0 | 1 | 0.0055 |
| h_302 | divinylchlorophyllide a biosynthesis | ok | 9 | 1 | cannot tell | 1 | 0 | 0 | 0 | 0.0042 |
| h_304 | glutamate-1-semialdehyde biosynthesis | ok | 10 | 15 | no | 3 | 0 | 0 | 3 | 0.0138 |
| h_305 | hydroxymethylpyrimidine biosynthesis | ok | 14 | 2 | cannot tell | 1 | 0 | 2 | 0 | 0.0058 |
| h_306 | galactono-1,4-lactone biosynthesis | abstract_only | 9 | 5 | yes | 1 | 0 | 1 | 3 | 0.0124 |
| h_307 | glutamate γ-semialdehyde biosynthesis | ok | 5 | 4 | cannot tell | 1 | 0 | 0 | 0 | 0.0022 |
| h_309 | pimeloyl-CoA biosynthesis | abstract_only | 1 | 2 | no | 1 | 0 | 0 | 2 | 0.0092 |
| h_310 | pyridoxine-5'-phosphate biosynthesis | abstract_only | 5 | 4 | yes | 1 | 0 | 1 | 3 | 0.0124 |
| h_311 | S-adenosyl-4-methylthio-2-oxobutanoate biosynthesis | ok | 0 | 3 | no | 0 | 0 | 0 | 0 | 0.0013 |
| h_315 | trehalose biosynthesis | ok | 9 | 3 | yes | 1 | 0 | 5 | 0 | 0.0058 |
| h_317 | dTDP biosynthesis | abstract_only | 3 | 7 | yes | 1 | 0 | 3 | 4 | 0.0120 |
| h_322 | Thiamine biosynthesis | ok | 17 | 23 | yes | 3 | 1 | 0 | 0 | 0.0116 |
| h_323 | Folic acid biosynthesis | abstract_only | 37 | 53 | yes | 6 | 0 | 9 | 3 | 0.0254 |
| h_324 | Fructose biosynthesis | ok | 3 | 51 | yes | 1 | 0 | 3 | 1 | 0.0089 |
| h_327 | Cystine biosynthesis | abstract_only | 3 | 2 | no | 2 | 0 | 0 | 2 | 0.0138 |
| h_331 | Phytomenadione biosynthesis | abstract_only | 10 | 7 | no | 2 | 0 | 1 | 3 | 0.0062 |
| h_337 | Xylose biosynthesis | ok | 1 | 0 | cannot tell | 1 | 0 | 0 | 0 | 0.0057 |
| h_338 | Pectin biosynthesis | abstract_only | 2 | 9 | cannot tell | 1 | 0 | 0 | 3 | 0.0125 |
| h_350 | Fucose biosynthesis | ok | 3 | 1 | cannot tell | 1 | 0 | 3 | 0 | 0.0033 |
| h_353 | Nonane biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0021 |
| h_354 | Aminoadipic acid biosynthesis | abstract_only | 1 | 23 | yes | 1 | 0 | 0 | 3 | 0.0148 |
| h_355 | Glucobrassicin biosynthesis | ok | 8 | 12 | yes | 1 | 0 | 4 | 1 | 0.0103 |
| h_359 | 9-[(2R,3R,4S,5R)-3,4-dihydroxy-5-(hydroxymethyl)tetrahydrofuran-2-yl]-1H-purin-6-one biosynthesis | ok | 1 | 0 | cannot tell | 1 | 0 | 1 | 0 | 0.0027 |
| h_360 | Isocitric acid biosynthesis | ok | 1 | 0 | yes | 1 | 0 | 1 | 0 | 0.0050 |
| h_364 | Xylopyranose biosynthesis | ok | 1 | 0 | cannot tell | 1 | 0 | 1 | 0 | 0.0043 |
| h_367 | Glucosamine biosynthesis | abstract_only | 2 | 15 | no | 1 | 0 | 2 | 3 | 0.0113 |
| h_370 | Glutaric acid biosynthesis | ok | 3 | 8 | no | 1 | 0 | 1 | 1 | 0.0092 |
| h_371 | Neoglucobrassicin biosynthesis | abstract_only | 22 | 7 | no | 5 | 0 | 4 | 1 | 0.0134 |
| h_374 | 1,4-Benzoquinone biosynthesis | abstract_only | 4 | 12 | cannot tell | 1 | 0 | 0 | 3 | 0.0093 |
| h_379 | (+)-Abscisic acid beta-D-glucopyranosyl ester biosynthesis | abstract_only | 0 | 6 | no | 0 | 0 | 0 | 1 | 0.0086 |
| h_381 | Citraconic acid biosynthesis | ok | 1 | 1 | yes | 1 | 0 | 1 | 0 | 0.0033 |
| h_382 | 2-Hydroxy-2-methylbutanedioic acid biosynthesis | abstract_only | 0 | 5 | no | 0 | 0 | 0 | 1 | 0.0083 |
| h_385 | Dextrin biosynthesis | ok | 1 | 0 | yes | 1 | 0 | 1 | 0 | 0.0027 |
| h_389 | Folinic acid biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0054 |
| h_393 | Dihydrofolic acid biosynthesis | abstract_only | 9 | 9 | yes | 2 | 0 | 5 | 3 | 0.0107 |
| h_396 | 3-Oxobutanoic acid, 9CI biosynthesis | ok | 0 | 1 | cannot tell | 0 | 0 | 0 | 0 | 0.0043 |
| h_397 | 5-(Aminomethyl)-2-methyl-pyrimidin-4-amine biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0036 |
| h_398 | Indolelactic acid biosynthesis | ok | 5 | 0 | cannot tell | 1 | 0 | 0 | 0 | 0.0069 |
| h_400 | N-Acetylglucosamine biosynthesis | abstract_only | 6 | 22 | cannot tell | 1 | 0 | 4 | 3 | 0.0188 |
| h_411 | 4-Hydroxybutyric acid biosynthesis | abstract_only | 8 | 4 | yes | 2 | 2 | 0 | 4 | 0.0148 |
| h_412 | Argininosuccinic acid biosynthesis | abstract_only | 12 | 1 | yes | 1 | 0 | 1 | 2 | 0.0092 |
| h_416 | Glucosamine 6-phosphate biosynthesis | abstract_only | 2 | 12 | yes | 2 | 0 | 2 | 3 | 0.0079 |
| h_418 | Inosine triphosphate biosynthesis | abstract_only | 13 | 5 | yes | 1 | 0 | 1 | 1 | 0.0054 |
| h_420 | 5-Aminoimidazole-4-carboxamide biosynthesis | abstract_only | 11 | 6 | no | 1 | 0 | 1 | 1 | 0.0064 |
| h_425 | 2'-Deoxyguanosine biosynthesis | abstract_only | 14 | 8 | yes | 9 | 0 | 2 | 3 | 0.0044 |
| h_426 | Mannose 6-phosphate biosynthesis | abstract_only | 6 | 6 | yes | 2 | 0 | 2 | 3 | 0.0103 |
| h_433 | 3-Aminopropanenitrile biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0029 |
| h_441 | (all-Z)-8,11,14-Heptadecatrienal biosynthesis | ok | 0 | 1 | cannot tell | 0 | 0 | 0 | 0 | 0.0041 |
| h_442 | Pyrophaeophorbide a biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0031 |
| h_443 | (3Z,6Z)-3,6-Nonadienal biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0080 |
| h_450 | Nicotinamide ribotide biosynthesis | ok | 5 | 0 | cannot tell | 1 | 0 | 0 | 0 | 0.0025 |
| h_452 | 2-(alpha-Hydroxyethyl)thiamine diphosphate biosynthesis | ok | 8 | 4 | cannot tell | 2 | 0 | 3 | 0 | 0.0069 |
| h_456 | Selenocystathionine biosynthesis | ok | 0 | 1 | no | 0 | 0 | 0 | 0 | 0.0037 |
| h_461 | Bovinocidin biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0009 |
| h_462 | PhosphoribosylformiminoAICAR-phosphate biosynthesis | ok | 10 | 1 | cannot tell | 1 | 0 | 0 | 0 | 0.0028 |
| h_464 | Methaneseleninic acid biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0030 |
| h_469 | Biliverdin biosynthesis | abstract_only | 2 | 17 | yes | 1 | 0 | 0 | 3 | 0.0123 |
| h_472 | 2-Oxohexanedioic acid biosynthesis | ok | 3 | 2 | no | 1 | 0 | 0 | 0 | 0.0039 |
| h_473 | Fructose 1-phosphate biosynthesis | ok | 0 | 1 | no | 0 | 0 | 0 | 0 | 0.0039 |
| h_474 | 2-Phosphoglycerate biosynthesis | ok | 3 | 21 | yes | 1 | 0 | 0 | 3 | 0.0132 |
| h_475 | Phosphohydroxypyruvic acid biosynthesis | abstract_only | 5 | 19 | yes | 2 | 0 | 0 | 3 | 0.0102 |
| h_476 | 2-Oxo-4-hydroxy-4-carboxy-5-ureidoimidazole biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0021 |
| h_483 | Coproporphyrin III biosynthesis | abstract_only | 11 | 2 | yes | 1 | 0 | 0 | 3 | 0.0049 |
| h_485 | Uridine diphosphate-N-acetylglucosamine biosynthesis | abstract_only | 5 | 2 | yes | 1 | 0 | 4 | 1 | 0.0031 |
| h_492 | Thiamine monophosphate biosynthesis | abstract_only | 8 | 9 | yes | 1 | 0 | 1 | 3 | 0.0114 |
| h_499 | Orotic acid biosynthesis | abstract_only | 8 | 0 | yes | 1 | 0 | 1 | 1 | 0.0025 |
| h_501 | Dhurrin 6'-glucoside biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0022 |
| h_510 | Malonyl CoA biosynthesis | ok | 30 | 3 | yes | 1 | 0 | 1 | 0 | 0.0017 |
| h_511 | Protochlorophyllide biosynthesis | ok | 13 | 26 | yes | 1 | 0 | 0 | 2 | 0.0135 |
| h_512 | Udp-xylose biosynthesis | ok | 8 | 12 | yes | 2 | 1 | 5 | 4 | 0.0164 |
| h_518 | Chitin biosynthesis | failed | 0 | 0 | cannot tell | 0 | 0 | 0 | 0 | 0.0029 |
