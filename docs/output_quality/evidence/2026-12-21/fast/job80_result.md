# Job 80: steps we have but only dashed. Nothing built (base d28f029f, no commits)

No condition gains found steps without adding at least as many extra ones on both set pairs, except ones worth 0 or 1 step.
Code unchanged: t2pw_slim/ +0 -0, tests/ +0 -0. tests/unit 371 passed, 0 survivors. No model calls, no full replay.
Live: about 600 KEGG requests and 40 UniProt requests at one per 2 s, no 403, cached in MAIN slim/.cache.

## Base (before = after)
dev24 and fresh24 from the j77 base replay; pb36 (tuning rows) and set32 from the saved ck72 runs.
| set | rows | gold | solid found | solid extra | dashed would add found | dashed would add extra |
|---|---|---|---|---|---|---|
| dev24 | 24 | 300 | 117 | 257 | 20 | 347 |
| fresh24 | 23 | 269 | 83 | 197 | 20 | 226 |
| pb36 | 23 | 672 | 448 | 334 | 70 | 514 |
| set32 | 32 | 289 | 215 | 237 | 24 | 439 |

## Joining steps (KEGG connect), if solid: steps, +found, +extra, steps matching gold
| condition | dev24+fresh24 | pb36+set32 |
|---|---|---|
| all | 82, +6, +72, 10 | 107, +6, +96, 13 |
| exact 4-part EC (gene is already required) | same as all | same as all |
| every EC of the reaction has a gene | 66, +5, +59, 7 | 83, +4, +74, 11 |
| one gene only | 49, +5, +41, 8 | 46, +6, +38, 10 |
| both ends on solid steps | 30, +4, +23, 7 | 56, +4, +48, 10 |
| from made and to used by solid steps | 15, +3, +11, 4 | 27, +4, +22, 7 |
| on the chain either way, turned to fit | 25, +6, +17 | 43, +5, +37 |
| neither end on a solid step | 15, +0, +15, 0 | 19, +1, +18, 1 |
| on the pathway's own map or module | 0, +0, +0, 0 | 1, +0, +1, 0 |
| on the map the frame read | 3, +0, +3, 0 | 2, +1, +1, 1 |
| only gene-backed reaction for the pair | 49, +4, +42, 7 | 64, +6, +57, 9 |
| only, and both ends on solid steps | 20, +2, +16, 4 | 33, +4, +29, 6 |
| only, exact EC, both ends, no hub | 15, +0, +14, 1 | 31, +4, +27, 6 |
Result: every non-empty condition of any size fails. Joins stay dashed (job 58 rule holds). Right about 1 in 8 by gold.
"Own map" is nearly empty because the frame already adds an own map's reactions, so a join is what is left outside it.

## Held Rhea steps, if solid
| condition | dev24+fresh24 | pb36+set32 |
|---|---|---|
| all | 25, +6, +17, 6 | 18, +3, +12, 6 |
| held because Rhea lists no EC | 13, +3, +9, 4 | 8, +2, +5, 3 |
| held because the organism has no gene for the EC | 12, +3, +8, 2 | 10, +1, +7, 3 |
| both ends on solid steps | 3, +2, +0, 3 | 10, +1, +6, 4 |
| from made and to used by solid steps | 2, +1, +0, 2 | 7, +1, +3, 4 |
| no EC, from made and to used | 1, +0, +0, 1 | 3, +1, +1, 2 |
| no EC, on the chain either way | 2, +1, +0, 2 | 4, +1, +2, 2 |
| a reviewed UniProt entry of the organism cites the Rhea id | 11, +3, +7, 4 | 8, +3, +3, 5 |
| same, only those held for no EC | 9, +2, +6, 3 | 5, +2, +2, 3 |
| UniProt cites it and both ends on solid steps | 2, +1, +0, 2 | 5, +1, +2, 3 |
Not built. The two "no EC, chain" rows pass or nearly pass on 4 to 6 steps picked after trying many conditions. That is noise.

## Measure only: dashed gene-backed map steps of a map that is not own (rulings A41, A43)
| condition | dev24+fresh24 | pb36+set32 |
|---|---|---|
| any non-own map | 61, +6, +42 | 136, +22, +102 |
| title has comma, "and" or slash | 61, +6, +42 | 120, +22, +86 |
| same, and every word of the name is in the title | 61, +6, +42 | 120, +22, +86 |
The comma titles cannot be opened as a group: 1 found for 4 to 7 extra.

## For the product owner: the one real fault found
The search loop's gate says a Rhea reaction with no EC cannot be checked against the organism. UniProt can check it: its
reviewed entries cite Rhea ids. 14 of the 21 no-EC held steps have such a gene. My hand read of those 14 (no page check,
from enzyme and compound names): 11 right, 3 wrong. Most right ones are not in PathBank.
Right: acyl-CoA dehydrogenase C12 (dev 101 r4), ether lipid steps (105 r17, r18), selenocystathionine lyase (112 r27),
pristanal and pristanate steps (212 r4, r5; phytanic r4, r5), retinol to 9-cis (pb36 23 r31), aconitase (pb36 3 r40),
cysteinylglycine hydrolysis (cysteine r79).
Wrong: dev 101 r2, r3, r5. They are the (3R) route of a peroxisomal enzyme in a mitochondrial pathway.
Gold counts: +2 found +6 extra on dev24+fresh24, so it fails this job's rule. Question: is "real but not in PathBank, 11 to 3"
enough to add the UniProt gene test? If yes it is about 8 lines in llm/agent_tools.py organism_reason, plus a replay.

## Not done, dead ends
- The last three "D" rows of causes.csv (no gene, paper hedges, reverse stated) are correct rules; not touched.
- KEGG's parser keeps no PATHWAY or MODULE lines (kegg_parse KEEP), so map membership was read through link/pathway. Not a
  product bug: no caller reads those keys from an entry.

## Scripts (C:/t/slimfetch/j80)
table.py <set> (facts_<set>.json), agg.py join|rhea, mapm.py, uni.py, tot.py, common.py, run.sh.

## ERRORS row (text only)
| A61 | Right steps stay dashed: joining steps, held Rhea steps, map steps of a non-own map | Job 80 tables on dev24, fresh24,
pb36 tuning and set32 (j80/RESULT.md): joins solid +6/+72 and +6/+96 (found/extra), no condition passes; Rhea held +6/+17 and
+3/+12; non-own maps +6/+42 and +22/+102 | These groups are mostly wrong or not in PathBank; no fact we hold separates them.
The one gap: a Rhea record without EC is "not checkable" although UniProt cites Rhea ids (hand read 11 right, 3 wrong,
gold +4/+8 over the four sets) | Nothing built. UniProt gene test for Rhea is the product owner's call |
