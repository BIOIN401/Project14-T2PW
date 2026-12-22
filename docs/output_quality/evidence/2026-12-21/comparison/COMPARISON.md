# Finished outputs compared with online references (interim, 2026-12-21)

Code `ce01af6b` for all runs here. Each chunk was checked by one Opus agent after the run finished, using KEGG REST,
Reactome, Plant Reactome, WikiPathways, papers it could open, and the PathBank database (read only, nothing saved as
gold). PathBank, SMPDB and MetaCyc web pages answer 403 to scripts here; the agents did not judge from them.
Every drawing in a chunk was rendered and opened. The method is in `BRIEF.md`; per-row detail in the chunk files.

| chunk | rows | reference steps | matched solid | matched possible | missing | wrong solid |
|---|---|---|---|---|---|---|
| plant01 | plant 1-20 | 146 | 90 | 7 | 48 | 157 |
| plant02 | plant 21-40 | 75 | 44 | 8 | 23 | 58 |
| plant03 | plant 41-60 | 48 | 25 | 6 | 17 | 85 |
| plant04 | plant 61-80 | 61 | 41 | 3 | 17 | 66 |
| plant05 | plant 81-100 | 104 | 62 | 8 | 34 | 112 |
| **plants** | **1-100** | **434** | **262** | **32** | **139** | **478** |
| pb01 | PathBank-style 1-9 (human) | 297 | 84 | 196 | 17 | 30 |
| pb02 | PathBank-style 10-18 (human) | 295 | 151 | 72 | 72 | 20 |

PathBank-style rows 19-36 were not checked by hand: they are scored by script instead (pb36_score_tune_ce01af6b.md: 240/672 found, 260 extras, 7/23 passing on the tuning rows; the 10 held-out rows only as a total, 47/135 found, 95 extras, 4/10 passing). Three names have no PathBank pathway entry: row 26 Phenylketonuria (disease page only), row 34 yeast Ergosterol biosynthesis and row 35 yeast Trehalose biosynthesis. Row 13 Cholesterol biosynthesis was matched to PW000050 Steroid Biosynthesis. "Wrong solid" counts every solid step outside the reference pathway. Chunks plant04 and plant05 split it: of 178 such steps, 36 are true errors (wrong chemistry, wrong organism or wrong direction) and 142 are real reactions that belong to a neighbouring pathway (outside). Plant05 alone: 26 true, 86 outside. PathBank holds no plant entry for any plant
row checked so far.

## What the chunks agree on

1. Plants: most wrong solid steps come from the paper extract when the paper is about a neighbouring topic (a
   downstream product, a breakdown route, another product of the same enzyme). Rows 1-20: 92 of 157; rows 21-40: 42
   of 58; rows 41-60: 73 of 85.
2. Plants: the KEGG rules that add map neighbours as solid were mostly wrong. Rows 1-20: grow 21 wrong, 0 right;
   on_route 13 wrong, 2 right; kegg_link 10 wrong, 0 right. Rows 21-60: grow 5 wrong, 0 right; kegg_link 8 wrong,
   2 right; on_route 2 wrong, 5 right. The KEGG module frame is mostly right (rows 1-40: 28 right, 5 wrong).
3. kegg_link flips a KEGG reaction with no stated step asking for it, which runs irreversible enzymes backwards
   (arginase, amine oxidase, Rubisco, GAPN, the pterin oxygenase). Job 56 refuses the O2 and water cases.
4. Human map-sized pathways (rows 1-9): most reference steps are present but only possible (196 of 297), few are
   missing (17) and few solid steps are wrong (30). The possible-or-solid line is too strict there, the opposite of
   the plant rows.
5. Fatty acid rows (plants 4, 11, 13, 14, 17) miss the shared synthase core when the paper does not state it.
6. Five plant names lost their leading locant in the batch list ("Methyl-1-propanol" for 2-methyl-1-propanol and
   similar, rows 30, 33, 34, 35, 38); searches for them came back empty. This is a fault of the input list.
7. Plant row 100 (prostaglandin E2 in Arabidopsis) still holds one wrong solid step, PGH2 to PGE2, made solid by the search loop (KEGG R02265 and Rhea). Arabidopsis has no cyclooxygenase, so the substrate is never made; the organism check passes on a homolog for EC 5.3.99.3. Not fixed this round (the ortholog check of job 52 was dropped because it lost two gold steps).
8. Drawing: pathway row 9 (52 steps, all possible) wrote no drawing, because the step cap left nothing to draw and the
   renderer failed on the empty model. Being fixed in job 57.
