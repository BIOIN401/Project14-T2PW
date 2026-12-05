# V34-A assessment: urea_cycle (2026-12-04)

Run: `urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict` (retry, topic line "Urea cycle"). Drawings made from
`pwml_ir.json`; served SBML built from `final_mapped.json` on code b434b767. PWML is not judged (PO, 2026-12-04).
Data: 25 reactions, 2 transports (both citrulline, mitochondrial matrix to cytosol), 4 regulation links, 12 biological
states. The urea cycle is stated three times (R1-R6 "hepatocytes", R7-R11 "hepatocyte", R12-R16 no cell type): known (D8).

## 1. Does anything drawn contradict the IR?

Edge check (script `work/cmp.py`): every IR substrate, product, enzyme and transport edge (113) is in each SVG, none
missing, none extra, in all three styles. Enzymes sit on the right steps; band and box placement matches each
reaction's state.

| # | style | contradiction | evidence |
|---|---|---|---|
| C1 | spine | R12's product edge to carbamoyl phosphate runs straight down through the R23 node and along the soluble guanylate cyclase catalysis line, then turns right into carbamoyl phosphate. It reads "soluble guanylate cyclase makes carbamoyl phosphate" and "R12 feeds R23". | `crops/spine_r12_r23.png`; `spine.svg` path `data-p="R12" data-ek="prod" data-e="compound:cmp_4"` `M355,906 L355,1086`; spine `node_edge_overlaps=5` while selfcheck says ok |

None in bands or cell. Minor: in bands, the R10 arrow to Fumaric acid lands on the node's corner (`crops/bands_r10r25.png`).

## 2. Can a reader see what turns into what, where, by which enzyme?

- **cell**: yes, best. Each cell type is a box with the mitochondrial matrix nested inside the cytosol, so the
  mitochondrion/cytosol split is plain. Steps and enzymes read left to right. But the page is 6574 x 1244 (aspect 5.3).
- **bands (= auto)**: steps and enzymes read, but places do not. 11 bands; mitochondrial matrix bands (3) and cytosol
  bands (5) are interleaved, the hepatocyte cytosol band (R10, R11, R25) sits between two mitochondrial bands, and the
  T2 transport band is at the very bottom, so citrulline travels 2607 px down and back up.
- **spine**: no. All compartments on one canvas, under-labels on every node ("all in cytosol unless labelled" but
  everything is labelled), 15 crossings, 10 lines through labels, and C1.

**Does the cycle read as a cycle?** No, in any style. The data has no ornithine transport back into the mitochondrion,
so cytosolic ornithine (R6, R11, R16) and mitochondrial ornithine (R3, R9, R13) are separate unlinked nodes and each
copy draws as two straight chains joined by one citrulline transport. That is faithful to the data. The one loop that is
in the data (R25 arginine to citrulline back to R10, the citrulline-NO cycle) does draw as a loop in bands and cell.

## 3. Best style

**cell**: the only style where the mitochondrion/cytosol split per cell type is obvious, 2 crossings, no lines through
nodes or labels. Auto drew **bands** (score 168 vs cell 206): the score rewards bands' narrower page and does not count
interleaved compartment bands or the 2607 px transport detour.

## 4. What reads well / what does not

Reads well:
- Enzymes sit directly above or below their step; two-enzyme steps (R10, R11, R13) show both.
- Side molecules (ATP, ADP, AMP, Pi, CoA, NADPH, water) are small dashed stubs, not main nodes.
- Regulation is hidden by default with a clear count (2 written, 1 withheld).
- cell: nested mitochondrion inside each hepatocyte box.

Does not:
- The urea cycle shows three times (known D8) and as open chains, not a ring.
- "hepatocytes" vs "hepatocyte", "macrophage" vs "macrophages", "cell" vs "cytosol" give separate bands/boxes (known D13).
- Empty space 52.5% bands, 54.1% cell (known D6); cell is very wide (6574 px).
- cell: the citrulline transports T1/T2 sit on a dashed lane at the top of the cell, not on the mitochondrion's edge
  (`crops/cell_hepatocytes_box.png`); the line climbs the whole cytosol to reach it.
- bands: interleaved bands and the bottom transport band (see 2).
- spine: C1, crossings, label clutter.

## 5. SBML (served.sbml)

| item | value |
|---|---|
| errors | 0 |
| warnings excl. 80601 | 3 (80501: compartment size not set, x3; known S6) |
| 80601 | 54 (known) |
| unconfirmed ids under `bqbiol:is` | 0 (16 `is` resources) |
| model name = title | yes: "Urea cycle dysregulation and arginine pathways in the pathogenesis of NAFLD and NASH (Review)." |
| species / reactions / compartments | 54 / 27 / 3 |
| taxon | 9606 only (Arabidopsis in IR species list is not in SBML; known D15) |
| regulation | SIRT5 = SBO:0000459 stimulator, galectin-12 = SBO:0000020 inhibitor: match payload |

Contradiction candidate: the SBML has one `c_cytosol` for hepatocyte, macrophage and hepatic stellate cell states. So
macrophage iNOS (r_22) and stellate-cell ODC1 (r_18) consume the same arginine/ornithine species as hepatocyte ARG1.
The payload keeps these cell types apart. The cell types survive only as notes on the compartment. Also "cell" vs
"cytosol" give two arginine/NO/iNOS copies (known D13/S4). R1-R16 copies collapse to identical reactions on shared
species (r_2/r_8/r_12 etc.), which is consistent with the data (known D8).

## 6. New defects (candidate tasks; not fixed)

| id | title | style | defect | evidence | proposed fix (drawing/export only) | size |
|---|---|---|---|---|---|---|
| N2 | Edge drawn through a reaction node | spine | A product edge passes through another step's node and along an enzyme line (C1); metric counts 5 node-edge overlaps but selfcheck passes | `crops/spine_r12_r23.png`; `metrics.json` spine `node_edge_overlaps=5` | Make reaction nodes and catalysis lines router obstacles; make `node_edge_overlaps>0` a selfcheck failure | M |
| N3 | Compartment bands interleaved, transport band far away | bands | Bands ordered so mito/cytosol of one cell type are not adjacent; T2 band at the bottom gives a 2607 px detour | `crops/bands_t2_band_order.png`, `crops/bands_t2_bottom.png` | Order bands by cell type, then compartment (mito next to its cytosol); place each transport band between its two ends; add longest edge and band interleave to `layout_score` | M |
| N4 | Mito-to-cytosol transport drawn at the top lane, not on the mitochondrion edge | cell | T1/T2 sit on a dashed lane at the top of the cell box (reads like the plasma membrane); related to D1 | `crops/cell_hepatocytes_box.png` | Put an organelle-to-cytosol transport on the organelle box's border | S-M |
| N5 | SBML merges different cell types into one compartment | SBML | hepatocyte, macrophage and stellate-cell cytosol share species, implying cross-cell substrate sharing | `served.sbml` compartment notes line 254; r_18, r_22 | Key SBML compartments on location + cell type (e.g. `c_cytosol__macrophage`), keep synonym merges (S4) separate | M |
| N6 | Cycle cannot be seen as a cycle | all | Same molecule in two compartments with no transport is drawn as two unrelated nodes | bands/cell PNGs, ornithine nodes | Display-only "also in mitochondrial matrix" cross-reference badge on such pairs (must not look like a transport). Missing ornithine transport itself is a PO/biology question | S |

Known N1 (tissue-only self-loop transports): not seen here; both transports are real compartment changes.
