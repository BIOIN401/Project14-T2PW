# V34-A assessment: artemisinin (PMC12022088, DHAA dehydrogenase alternative route)

Assessor: V34-A (opus), 2026-12-04. Inputs: run dir `C:/t/vis-runs/new1203-out/legs/artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict`
(`pwml_ir.json`, `final_mapped.json`), SVG/PNG/SBML under this folder. Drawing and export only; biology accepted as is.
Scratch scripts used (read-only): `dump_ir.py`, `dump_proc.py`, `dump_payload.py`, `dump_sbml.py`, `crop.py`. Crops in `crops/`.

## Numbers

| style | W x H | crossings | backward | overlaps | selfcheck | empty % | score (lower wins) |
|---|---|---|---|---|---|---|---|
| auto (= spine) | 2056 x 560 | 7 | 0/12 | 0 | ok | 30.3 | 66.8 |
| bands | 2234 x 552 | 4 | 0/12 | 0 | ok | 38.9 | 70.05 |
| **cell** (best by eye) | 2667 x 650 | **2** | 0/12 | 0 | ok | 48.2 | 69.86 |
| spine | 2056 x 560 | 7 | 0/12 | 0 | ok | 30.3 | 66.8 |

SBML: 0 errors, 24 warnings (19 x 80601, 5 x 80501 compartment size unset), 0 ids under `bqbiol:is` (all `isRelatedTo`),
0 unconfirmed under `is`, model name = paper title. 19 species, 12 reactions, 5 compartments.

## 1. Does anything drawn contradict the IR/payload?

All 12 IR reactions are drawn in every style with the right substrates, products, direction and enzymes
(R1 P26L + AaDHAADH; R2 AaDHAADH; R3 ADS; R4 CYP71AV1; R5 CYP71AV1 + ALDH1; R6 DBR2; R7 ALDH1 + AaDHAADH;
R8 ADH1 + CYP71AV1; R9 none; R10 FPS with IPP + DMAPP; R11 CYP71AV1; R12 ADH1). No extra or missing edge, no
compound drawn twice by the renderer.

One contradiction:
- **Compartment label (bands, cell): "cell · cell line".** Every reaction is in `bs_1` "glandular trichome state"
  (location cell, tissue glandular trichomes, no cell type). "cell line" is the cell type of `bs_4`, a placement-only
  state that holds no reaction. The drawing names a cell type the reactions do not have and drops their tissue.
  Tissue dropped = known; borrowing another state's cell type is new (see 6, N1). Spine says "all in cell unless
  labelled" (tissue dropped, known).

Data notes for the PO (not drawing defects, nothing to fix in render): "artemisinol" (R4 product, AOH) and
"artemisinic alcohol" (R12 product) are the same molecule in the paper and appear as two nodes; DHAA carries
dehydroascorbic-acid ids (KEGG C00425, HMDB0001264, BioCyc L-DEHYDRO-ASCORBATE); R12 is AO -> alcohol, the reverse of R8.

## 2. Can a reader see what turns into what, where, by which enzyme?

- **spine / auto:** the trunk is IPP -> FPP -> AD -> artemisinol -> AO -> R5 -> DHAA -> R2 -> artemisinic acid. It
  ends on artemisinic acid; the product artemisinin hangs below; the paper's main DBR2 route is a bottom detour.
  Enzymes stacked over R4 and R5 belong to R11 and R12 (crops `spine_R4_R11_enzymes.png`, `spine_R5_R12_enzymes.png`).
- **bands:** same layout as cell, one band "cell / cell line". Flow reads left to right, branch at AO is clear; 4 crossings.
- **cell:** the clearest. AO forks into three: up (R6 DBR2 -> DHAO -> R7 -> DHAA), straight (R12), down (R5 -> AA).
  DHAA -> R9 -> artemisinin ends the main row. Enzymes sit on their own steps except AaDHAADH for R7 (long detour).

**Branch point and two routes:** the branch point (artemisinic aldehyde) reads well in bands and cell. The main
(DBR2) route reads well in bands and cell, badly in spine. The alternative route (AO -> AA -> DHAADH -> DHAA) reads
badly in all three: AA is placed last on the right, after artemisinin, so R1 (AA -> DHAA) runs back left along the
bottom and R2 (DHAA -> AA, the reverse step) is the one that reads forward. A reader sees "DHAA ends in artemisinic
acid".

## 3. Best style

**cell**: 2 crossings, product last on the main row, the AO fork shows both routes. Auto drew spine (lowest score
66.8): the score rewards spine's compact width and 30 % empty space and cannot see which node ends the trunk or
enzymes parked on the wrong step (known D9, score blind to semantic placement). Copied to `../png/artemisinin.png`.

## 4. Reads well / does not

Reads well:
- All 12 steps, all enzymes, correct direction, R# chips match data, no jargon, no truncation.
- Branch point AO is visible as a three-way fork (bands, cell).
- No currency molecules on the main row; the one two-substrate step (R10) is tidy.

Does not:
- Alternative route drawn backwards (AA placed after artemisinin; R1 loops back) in all styles.
- Crossing hops sit on arrowheads: cell R2 line hops R9 at artemisinin's arrowhead; at AA the R5 arrowhead sits on
  the outgoing R1 line (crop `cell_R2_R9_artemisinin.png`); spine R5 arrow into AA hops the R1 line at the head
  (`spine_AA_R1_R2_loop.png`). `arrow_pileups` = 0, so the metric misses it.
- Spine: catalysis line from CYP71AV1 to R5 runs along R5's product line for ~110 px (`spine_R5_R12_enzymes.png`);
  `edge_overlaps` = 0.
- Repeated enzymes drawn per step (CYP71AV1 x4, AaDHAADH x3): known (D8-type repetition).
- Empty space 48 % in cell, 39 % in bands: known (D6). "cell · cell line" plus a second "cell" heading in cell style
  (double label).

## 5. SBML

| check | value |
|---|---|
| errors | 0 |
| warnings excl. 80601 | 5 (80501, compartment size unset; known S6) |
| ids under `bqbiol:is` / unconfirmed | 0 / 0 |
| model name = title | yes |
| direction / stoichiometry | all irreversible, stoich 1: known (S3) |

Contradictions with the payload:
- **artemisinin is in `c_unspecified_location`** while its producer DHAA (R9) is in `c_cell`, with no transport.
  The payload places artemisinin in two states that both have location "cell". Likely cause: the two payload states
  share the name "glandular trichome state" (one at location cell, one at location glandular trichomes); the
  exporter maps state name -> location, the second wins, artemisinin gets two locations and falls to unspecified
  (`clean_model/export/sbml.py:247-256`, `:330-334`). New (N4).
- Compartment `glandular trichomes` (a tissue) is listed but empty; `cytoplasm` and `nucleus` listed, empty; the payload's
  "cytosol" appears only as "cytoplasm": known (tissue dropped, cytosols merged, S4).
- All 6 complexes and AaDHAADH(P26L) sit in unspecified location; AaDHAADH sits in cell. The payload places the
  proteins (ADH1, FPS cytosol; ADS, CYP71AV1, DBR2, ALDH1 cell) but the complexes carry no placement. Minor.
- DHAA `isRelatedTo` dehydroascorbic-acid ids: data (mapping), not export. Correctly not under `is`.

## 6. New defects (candidate tasks)

| id | title | style(s) | defect | evidence | proposed fix (drawing/export only) | size |
|---|---|---|---|---|---|---|
| N1 | Region label borrows another state's cell type | bands, cell | Region "cell · cell line" while the reacting state is glandular-trichome tissue, no cell type; "cell line" comes from a placement-only state at the same location | `cell.svg`/`bands.svg` text "cell line"; `crops/cell_label.png`, `crops/bands_label.png`; IR `bs_1` vs `bs_4` | Label a region only with cell type/tissue common to every state merged into it; otherwise the location name alone (or list both) | S |
| N2 | Enzyme stacked over a step it does not catalyse | spine | The CYP71AV1 directly above R4 is linked to R11; ADH1 above R5 links to R12; the right enzymes detour from the top row | `crops/spine_R4_R11_enzymes.png`, `crops/spine_R5_R12_enzymes.png` | Assign enzyme slots per step before row stacking (an enzyme takes the slot on its own step's column); selfcheck: enzyme node x within step chip span | M |
| N3 | Crossing hop on an arrowhead / catalysis line merged into a product line | all | A line hop sits on the last 10 px of an arrow; spine CYP71AV1->R5 shares R5's output segment | `crops/cell_R2_R9_artemisinin.png`, `crops/spine_AA_R1_R2_loop.png`, `crops/spine_R5_R12_enzymes.png` | Router: keep crossings > 20 px from arrowheads; forbid catalysis lines on product segments; add both to metrics (`arrow_pileups`, `edge_overlaps` read 0 here) | M |
| N4 | SBML: duplicate state names send a compound to unspecified location | SBML | Two payload states named "glandular trichome state" at different locations; artemisinin exported to `c_unspecified_location`, contradicting the payload (cell) and its producer R9 | `served.sbml` species `s_5_unspecified_location`; `final_mapped.json` biological_states 1 and 3 | Key states by index/IR key, not by name, when building the state -> location map | S |
| N5 | Reversible pair drawn with the reverse step forward | all | For R1/R2 (AA <-> DHAA) the layout places AA last, so the alternative route (AA -> DHAA) reads backwards and the trunk ends on AA, not artemisinin | full PNGs; `crops/spine_AA_R1_R2_loop.png` | When two steps are exact reverses, order columns by the step that feeds the pathway's terminal product (here DHAA -> artemisinin), draw the reverse as a return arc | M |
