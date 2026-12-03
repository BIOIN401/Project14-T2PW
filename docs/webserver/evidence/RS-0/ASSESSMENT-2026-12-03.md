# ASSESS-WEB-SBML: web diagram and SBML, 9 pathways (2026-12-03)

Read-only assessment. Code: `C:/t/night1202` = webserver/refactor `74754359`. Pictures: `C:/t/draw1203/web/<slug>/{auto,bands,cell,spine}.png`.
Data: `C:/t/vis-pw12-work/show/d1203/<slug>/` and `C:/t/vis-pw12-work/item6/d1203/ent-item6/`.
Everything written by this task is under `C:/t/draw1203/assess/`:

| What | Where |
|---|---|
| Scripts | `scripts/` |
| Metrics | `svg_metrics.json`, `extra_metrics.json` |
| IR dumps | `ir_dump.txt` |
| Zoom crops | `zoom/*.png` |
| Served and legacy SBML per pathway | `sbml/<slug>/{served,legacy}.sbml` |
| SBML validation summary | `sbml/summary.json`, `sbml/report.txt` |

## 0. How this was measured, and limits

- **Shipped metrics.** `metrics.json` (from `draw.py`) and `svg_layout_metrics` plus `layout_score` (`vision/checks/layout_metrics.py:335`, `:551`), re-run on all 36 SVGs (`svg_metrics.json`).
- **New counts I defined** (`scripts/extra.py`, `extra_metrics.json`). The shipped score does not take these:
  - `backward_products`: product arrows pointing right to left by more than 30 px.
  - `arrow_pileups`: two arrowheads landing within 12 px of each other on one node.
  - `near_parallel`: two lines 1.5 to 12 px apart, running side by side for at least 30 px.
  - `crossband`: a non-transport line that leaves its band.
  - `empty cells`: the share of 200 px grid cells holding no node and no line (`scripts/ink.py`).
- **Content check.** I compared `final_payload.json` with `pwml_ir.json` (`scripts/fpcmp2.py`):
  - compounds, proteins, reactions, transports and interactions are equal in 9 of 9;
  - ceramide has 9 complexes in the IR against 8 in the payload, because the writer generates one.
- **Drawing against data.** The shipped `selfcheck` passes 36 of 36, so every reaction, transport and participant in the IR is drawn.
- **Hidden by default.** Regulation links are hidden by design and come back with the toggle.
- **SBML validity.** Checked with python-libsbml 5.21.1 (`checkConsistency`), by a delegated Sonnet worker. I spot-checked its main claims myself (section 3).
- **Not done.** No biologist judged readability. The pictures were looked at as 1600 px PNGs plus zoom crops. No PathWhiz import was run.

## 1. Headline

**Diagram.** Every element of the data is drawn (selfcheck 36/36), there are no node overlaps (0 in 36), and the shipped "line through a box" count is 0 in 36. It is not yet "perfect":

- **Wrong compartment pictures**, in 3 pathways in some style:
  - a bacterium drawn with an "intracellular" organelle;
  - the synapse drawn inside the cell;
  - the ER-to-Golgi CERT transport drawn through the plasma membrane.
- **Internal jargon on the canvas:** "unplaced (auto state)", "boundary (no membrane compartment recorded)", "cell type not stated".
- **Wrong "same as T#" chips** on transports that move between different places.
- **Crossings:** 70 in total across the 9 auto drawings; 19 in coenzyme-a alone.
- **Wrapped drawings read right to left** in their second row (up to 9 of 20 product arrows backward), and repeat a band label with a gap.
- **Empty space:** 53 to 64% of the canvas is empty in 7 of 9.
- **Side molecules** (ATP, AMP, NADH, SAM spelled "S-adenosyl L-methionine", Mg2, MgCl2) are drawn as main-chain nodes.
- **Repeated steps in the data.** Most of what makes lipid-a and chlorophyll hard to follow is in the data, not the renderer. Changing that needs a PO ruling.

**SBML.**

- **What is served.** The web server serves the clean-model SBML: `vision/generate.py:136` `_sbml` over the quarantined view (`:121`). `ours.sbml` has the same species, compartment and reaction sets as the regenerated served file in 9 of 9. It differs only in run date and the omission notes, because the server passes no `run_dir`.
- **Legacy exporter.** `sbml/json_to_sbml.py` is not served (`service/post_run.py:174` `build_legacy_sbml=False`).
- **Validity.** All 9 served files are valid L3V2 with 0 errors and 60 to 392 warnings (mostly units). They are complete against the PWML.
- **Defects:**
  - weak or unverified ids are asserted as `bqbiol:is`;
  - species that no reaction uses (0 to 62 per file);
  - no stoichiometry or stated direction (`reversible="false"` on every reaction);
  - synonym compartments;
  - the model is named by its PMCID instead of the paper title;
  - no layout or render package.

## 2. Diagram: cross-pathway numbers (auto style, default view)

| pathway | auto drew | W×H | score (auto/bands/cell/spine) | cross (full view) | bends | lines through text | trunc. labels | extra drawings | backward arrows | arrow pile-ups | empty cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| menaquinone | cell | 2929×1164 | 38.1 / 46.6 / 38.1 / 95.7 | 1 (1) | 5 | 2 | 1 | 3 | 0/11 | 0 | 57% |
| enterobactin | cell | 2140×860 | 63.1 / 68.1 / 63.1 / 84.9 | 7 (23) | 23 | 1 | 0 | 2 | 0/11 | 1 | 53% |
| ent-item6 | cell | 2195×860 | 49.8 / 51.6 / 49.8 / 95.4 | 6 (8) | 23 | 1 | 0 | 2 | 0/9 | 0 | 64% |
| lipid-a | bands, anat | 4145×2620 | 215.8 / 215.8 / 264.9 / 347.3 | 17 (23) | 68 | 4 | 5 | 15 | 1/30 | 1 | 64% |
| ceramide | bands, flow | 2975×1168 | 78.9 / 78.9 / 135.8 / 152.8 | 7 (7) | 19 | 1 | 0 | 7 | 3/16 | 3 | 56% |
| chlorophyll | bands, anat, 2 tiers | 3248×1770 | 58.9 / 58.9 / 118.5 / 81.3 | 6 (17) | 15 | 1 | 0 | 7 | 9/20 | 0 | 54% |
| coenzyme-a | spine, 2 tiers | 1502×836 | 95.6 / 114.3 / 113.7 / 95.6 | 19 (19) | 26 | 0 | 0 | 3 | 5/11 | 0 | 30% |
| sour-taste | bands | 1106×688 | 31.2 / 31.2 / 42.3 / 57.9 | 0 (0) | 9 | 5 | 0 | 5 | 0/0 | 0 | 38% |
| furochromone | bands, flow, 2 tiers | 1352×1004 | 54.2 / 54.2 / 60.6 / 65.1 | 7 (7) | 27 | 0 | 0 | 0 | 6/10 | 0 | 43% |

Notes on the table:

- Every crossing is drawn with a line bridge ("hop"), so crossings and hops are equal.
- "Extra drawings" counts additional drawings of a non-currency compound (the `duplicate_names` metric).
- "Empty cells" is the share of 200 px cells with nothing in them.
- Node overlaps are 0 in all 36 drawings.
- Edge-on-edge overlaps (lines on top of each other) are 0 in every auto drawing. They are 1 to 3 in some spine and cell drawings.
- The auto pick is always the lowest `layout_score`, by construction (`diagram/__init__.py:23-45`).
- `metrics.json`'s `auto_pick_style` is only the first candidate (`pick_style`), not what was drawn. It differs from the drawn style for 6 of 9.

## 3. Per pathway

### menaquinone (*L. lactis*). auto = cell. `web/menaquinone/auto.png`, `bands.png`; zoom `zoom/men_r1.png`

| check | finding |
|---|---|
| compartments | **"intracellular" is drawn as an organelle box inside the bacterium**, with T2 (cytoplasm to intracellular) labelled **"organelle boundary"**. Cytoplasm and intracellular are synonyms in the data (3 states). Header: "cell · cell type not stated". |
| transports | T1 (intracellular to extracellular) and T2 both carry a "same as" chip pointing at each other, but they are different moves. Longest line 1120 px, from DHNA at R8 to T1. |
| reactions | R1 chorismate to isochorismate takes its substrate from the chorismate drawn after R2 (the reverse step). The result is a U-turn line under the row, so the reader sees chorismate as a product before it is a substrate. R13 (chorismate to DHNA, cytoplasm) floats as a second chorismate and a third DHNA. R9 and R10 carry "×2 in data" (correct merge of duplicate steps). |
| labels | 1 truncated: "2-succinyl-5-enolpyruvyl-6-hydroxy-3…" |
| crossings / space | 1 crossing. Node ink 2.6% of the canvas, 57% empty cells: a long thin row inside a large cell box. |
| missing or wrong vs data | Nothing missing. 1 inhibition (DHNA inhibits MenD) is hidden behind the toggle. |
| best style? | Cell ties wrapped bands on score but is semantically wrong. Bands prints "boundary (no membrane compartment recorded)" twice and reads right to left in its second row (4 backward arrows). With the compartment fix (D1), cell is best. |

### enterobactin (*E. coli*). auto = cell. `web/enterobactin/auto.png`; zoom `zoom/ent_r4r6.png`

| check | finding |
|---|---|
| reactions | 2,3-DHB to enterobactin is drawn twice: R4 (direct, with L-serine) and R6 (via DHB-AMP). R7 (= R1 + R2 lumped, both enzymes) runs under R1 and R2 and adds 4 crossings around it. L-serine fans out to R4 and R6 and crosses the R4 product line. Two arrowheads pile up on "enterobactin". |
| side molecules | ATP (white "small" node, 130 px below R5), AMP (on the main row as R6's first product) and pyrophosphate are full nodes. "Adenosine triphosphate" and "Adenosine monophosphate" are not in the name-only currency list (`vision/currency.py:9-13`). |
| compartments | Outer membrane band holds TonB and TolC. The inner membrane state (bs_4) is unused and correctly not drawn. Header: "cell type not stated". |
| transports | T1 export through TolC, T2 ferric-enterobactin import through TonB (data, outer membrane only). |
| crossings | 7 in the default view, **23 with regulation shown**. 11 interactions hidden (3 inhibit, 8 bind or other), and 5 molecules appear only in them. |
| missing or wrong | Nothing missing. |
| best style? | Cell (63.1) beats bands (68.1). Agree. |

### ent-item6 (E. coli, item-6 rerun). auto = cell. `web/ent-item6/auto.png`

| check | finding |
|---|---|
| reactions | R7 (LDH: pyruvate + NADH to lactate + NAD+) is off-topic for enterobactin. NADH and NAD+ are full nodes, and the R7 lines loop back across the row. |
| transports | T1 export (TolC) plus T2 enterobactin import (TonB) plus T3 ferric-enterobactin import (TonB, drawn twice). Export and re-import of the same molecule draw a closed loop at the right edge. |
| crossings / space | 6 (8 with regulation), 23 bends, 64% empty cells. |
| missing or wrong | Nothing missing. 4 inhibitions hidden. |
| best style? | Cell (49.8) and bands (51.6) are close. Bands has 5 crossings but an aspect of 3.2. Either is acceptable. |

### lipid-a (*E. coli*). auto = bands (anatomical order). `web/lipid-a/auto.png`; zoom `zoom/lipa_cyto.png`, `lipa_transports.png`, `lipa_right.png`

| check | finding |
|---|---|
| reactions | **30 reactions for about 9 Lpx steps:** LpxC ×3 (R1, R8, R17), LpxD ×5 (R2, R9, R18, R24, R25), LpxH ×3, LpxB ×2, LpxK ×4, WaaA ×4, LpxL ×5, LpxM ×2, with varying compound spellings. Only R8 and R17 are identical, so only they merge (×2). No single thread is followable. This is **data (Stage 1 / merge)**. |
| compartments | 11 states in 7 bands. Three spellings of each inner-membrane leaflet are merged into one lane, with "= …" alias lines in about 7 px text that spill over the lane edge. A generic "membrane" band holds R26 to R28 apart from the inner membrane. The inner-membrane band is about 4000 px wide, with 4 steps at the far right. |
| transports | 7 transports of core-lipid A, Kdo-lipid A and LPS in overlapping variants. T1, T2 and T4 are MsbA flips, T3 and T5 are Lpt. Their "same as" chips mix different moves. Junction lines run 300 to 600 px through intermediate lanes. |
| labels | **5 truncated** complex names ("UDP-3-O-(R-3-hydroxymyristoyl)-glucosamine N-…", which is LpxD named by its substrate). R6, R13 and R27 have no enzyme. |
| crossings / space | 17 crossings (23 with regulation), 68 bends, 15 lines over 400 px (longest 1268), 4 lines through text, 64% empty cells, node ink 3.3%. At 1600 px page width the text is about 5 px and unreadable. |
| missing or wrong | Nothing missing. 6 regulation links hidden. |
| best style? | Bands (215.8) beats cell (264.9) and spine (347.3). Agree, but no style is readable until the data is de-duplicated. |

### ceramide-sphingolipid (human). auto = bands (flow). `web/ceramide-sphingolipid/auto.png`; zoom `zoom/cer_ceramide.png`

| check | finding |
|---|---|
| transports | **T1 (CERT, ER to Golgi) is drawn in the "plasma membrane" band.** CERT works at ER-Golgi contacts; the plasma membrane is merely the first membrane the renderer finds (`render.py:704-709`). |
| reactions | Ceramide is a hub with 5 lines. **3 arrowheads land within 12 px** of each other on ceramide (R6, R10, R14) and 1 more comes from R3. R3 (sphinganine to ceramide, no enzyme) parallels R5 and R6. R10 and R14 are both sphingomyelin to ceramide. R1 and R4 merge as ×2 (correct). |
| compartments | ER, plasma membrane, Golgi apparatus, lysosome and medial Golgi: 5 bands for 15 steps. Golgi and medial Golgi are separate. Ceramide is drawn in 4 bands, sphingomyelin ×3, phosphorylcholine ×2, glucosylceramide ×2. |
| crossings / space | 7 crossings, 3 backward arrows, 56% empty cells (lower bands hold 1 to 2 steps each). |
| missing or wrong | Nothing missing. |
| best style? | Bands (78.9) beats cell (135.8, aspect 4.85). Agree. |

### chlorophyll (*A. thaliana*). auto = bands (anatomical order, 2 tiers). `web/chlorophyll/auto.png`; zoom `zoom/chl_r16.png`, `chl_r11.png`

| check | finding |
|---|---|
| wrap | **The "plastid" band is drawn twice** (tier 1 and tier 2) with the thylakoid-membrane band between them. The wrap connector (protoporphyrinogen IX to R7, 902 px) crosses the thylakoid band. Tier 2 reads right to left: **9 of 20 product arrows point backward.** |
| reactions | Mg-chelatase is stated in two compartments (R8 thylakoid, R19 plastid), so protoporphyrin IX, Mg2 and Mg-Proto IX are each drawn twice. Both Chlide a to Chlide b (R15) and chlorophyll a to b (R18) are present. R14 chlorophyll synthase takes geranylgeraniol (data). R20 Pchlide to singlet oxygen has no enzyme. Enzyme stacks of 3 sit on R7, R11 and R16. "S-adenosyl L-methionine" is not recognised as currency (spelling), so it is a full node. |
| compartments | The etioplast band holds 1 reaction (R21). The nucleus state is unused (its genes live only in hidden interactions). |
| regulation | **31 interactions hidden** (16 binding, 3 activate, 7 inhibit, 3 regulation, 2 component_of). 36 molecules appear only in them. With regulation shown: 17 crossings, 54 bends. |
| crossings / space | 6 crossings, 54% empty cells. |
| missing or wrong | Nothing missing. |
| best style? | Wrapped bands (58.9) beats spine (81.3) and cell (118.5, 6310 px wide, aspect 5.46). Agree on bands, but unwrapped bands would avoid the repeated plastid band. That option is not a candidate today. |

### coenzyme-a (*B. subtilis*). auto = spine (2 tiers). `web/coenzyme-a/auto.png`, `bands.png`

| check | finding |
|---|---|
| reactions | The main chain is clear (R1 to R3 on top, R4 to R7 below), but **the lower row runs right to left** (5 of 11 arrows backward). The side branch (R8 to R11 plus 3 transports) in the middle has **19 crossings**, the most of any of the 9: the cysteine line to R5 runs about 600 px down through the middle, and the pantetheine line to R9 crosses 6 lines. |
| transports | T1 to T3 are captioned "extracellular → cytoplasm". Extracellular molecules sit inside the spine with an "extracellular" chip (acceptable). CoaX is drawn as the T3 transporter (data). |
| space | Compact: 30% empty cells, the best of the 9. |
| missing or wrong | Nothing missing. 2 regulation links hidden. |
| best style? | Spine (95.6) beats cell (113.7) and bands (114.3, 18 crossings, aspect 3.6). Agree. |

### sour-taste (mouse, transports only). auto = bands. `web/sour-taste/auto.png`, `cell.png`

| check | finding |
|---|---|
| labels | **"unplaced (auto state)" band.** The data's location is "cell", just without a cell type (`render.py:172-177`). |
| chips | **"same as" chips on 6 of 7 transports are wrong.** T1 (saliva to cell), T3 (cell to cytosol) and T5 (cell to cell) are different moves (`render.py:308`). |
| compartments | "cell" and "cytosol" are separate bands. "synaptic vesicles" and "synapse" are cell-interior bands; in `cell.png` **the synapse is a box inside the cell** (`comp_role`, `render.py:73-94`: "synapse" falls to organelle). |
| data oddities (PO) | T5 moves H+ from cell to cell (a no-op). T2 releases 5-HT into saliva. Ca++ enters from saliva straight into the cytosol. |
| lines | 5 lines through text. In `cell.png` the T1 line crosses the "cell · Type III cells" title. 0 crossings. |
| legend | The white fill of H+ and Ca++ (ion or cofactor "small" class, `diagram.css:72`) is not explained (`legend_plan`, `render.py:1832`). |
| best style? | Bands (31.2) beats cell (42.3). Agree, after the label fixes. |

### furochromone (*S. divaricata*). auto = bands (flow, 2 tiers). `web/furochromone/auto.png`, `cell.png`

| check | finding |
|---|---|
| labels | **"unplaced (auto state)" is printed twice** (once per tier), with an empty gap band between. The only state's location is "cell". |
| wrap | Tier 2 reads right to left (6 of 10 arrows backward). 2 wrap connectors, visamminol to R4 and R6, each about 500 px. |
| reactions | R2 and R10 (the same SdPT prenylation; R10 adds MgCl2) are two junctions that cross each other. MgCl2 is a full node. The UDP-Glc line to R9 crosses SdOMT's enzyme line. SAM is copied as a dashed local node for each use (by design, legend explains). SAH and UDP are not drawn because the data does not state them. |
| crossings | 7 crossings. |
| missing or wrong | Nothing missing in the drawing. **In the PWML the only biological state has species *Arabidopsis*** (see D15). |
| best style? | Wrapped bands (54.2) beats cell (60.6, 8 crossings, one row left to right, aspect 3.42). **I prefer cell:** it reads in one direction, has no repeated band, and costs one extra crossing. The score has no term for reading direction. |

## 4. SBML (served = clean model; `sbml/<slug>/served.sbml`)

| pathway | libsbml errors / warnings | species / compartments / reactions | IR compounds / proteins / complexes / reactions / transports / interactions | species no reaction uses |
|---|---|---|---|---|
| menaquinone | 0 / 122 | 38 / 4 / 15 | 13/8/9/13/2/1 | 12 |
| enterobactin | 0 / 102 | 30 / 6 / 9 | 12/9/6/7/2/11 | 9 |
| ent-item6 | 0 / 111 | 33 / 6 / 10 | 13/10/8/7/3/4 | 9 |
| lipid-a | 0 / 281 | 85 / 13 / 37 | 32/13/14/30/7/6 | 23 |
| ceramide | 0 / 116 | 34 / 7 / 16 | 13/8/9/15/1/0 | 6 |
| chlorophyll | 0 / 392 | 124 / 10 / 21 | 25/40/33/21/0/31 | 62 |
| coenzyme-a | 0 / 146 | 46 / 4 / 14 | 15/17/11/11/3/2 | 17 |
| sour-taste | 0 / 60 | 14 / 9 / 7 | 3/1/0/0/7/0 | 3 |
| furochromone | 0 / 64 | 20 / 2 / 10 | 13/1/7/10/0/0 | 0 |

**Structure.**
- All 9 are L3V2 with only `l3v2extendedmath`: no layout, render, fbc, groups or qual package.
- There are 0 unit definitions. The top warnings are 99508, 20616, 80601 and 20518 (units and initial values).
- SBML reactions equal IR reactions plus transports in 9 of 9.

**Representation.**
- Transports use SBO:0000655 with one species per compartment.
- Enzymes are `modifierSpeciesReference` with SBO:0000013. I verified furochromone: 12 of 12.
- Interactions appear only in the `t2pw:interactions` custom annotation.
- Complex membership appears only in `t2pw:member`, with no `bqbiol:hasPart`.
- Every reaction has `reversible="false"` and no species reference has stoichiometry. In coenzyme-a: 15 reactions, 0 stoichiometry attributes.

**Ids.** I verified by name and known ids: ATP, AMP, L-serine, chorismate, chlorophyll a and b, 5-aminolevulinate, pantothenate, SAM, 5-HT, H+ and enterobactin are all right.

- **Suspect: `CHEBI:1146900` for coenzyme A** (CoA-SH and "coenzyme A", 2 species).
  - The value comes from PathBank's own compound 1099 record (`pwml_ir.json` candidates). KEGG C00010 and PubChem 6816 on the same row are right.
  - The canonical ChEBI id for CoA is 15346. I did not check online whether 1146900 exists.
- **Unverified ids are still asserted as `bqbiol:is`.** The PathBank-derived ids carry `matchType="legacy_pathwhiz_id_unverified"`: 67 occurrences in coenzyme-a, and per the worker 32 in menaquinone, 46 in enterobactin, 66 in ceramide and 68 in chlorophyll.
- **Model metadata.**
  - Model name = PMCID: `name="PMC11961743"` (furochromone). The paper title is in `final_payload_pathway` but is unused.
  - `hasTaxon` is right (furochromone has 1 taxon, 203717, and no Arabidopsis).
  - Served files lack the omission notes, because `generate.py:136` passes no `run_dir`.

**Lost compared with the PWML.**
- Nothing structural.
- The PWML's `direction=">"` and `stoichiometry=1` are writer defaults, not stated facts, so the clean model leaving them out is consistent with "nothing invented". The cost is that SBML tools see an undirected, unitless network.
- The PWML's x/y layout (layout v2) is not carried: there is no layout package.

**Legacy exporter** (not served; `sbml/<slug>/legacy.sbml`).
- It writes L3V1 with invented `stoichiometry="1"` and `initialAmount="1"`, the deprecated `urn:miriam` form, and `uniprot:Unknown` (33 in chlorophyll).
- It is worse than the clean model, except that it has a PathWhiz-like layout option (`sbml/add_pathwhiz_layout.py`).

**Verdict.** The served SBML is valid and complete against the PWML. As a modelling file it is not yet "perfect": the confidence of its ids, the unused species, units, metadata and the missing layout all need work.

## 5. Defects ranked (how much they hurt a reader)

B = blocking (false or misleading statement), M = major (reader loses the thread or the file misleads tools), m = minor. "PO" = needs a biology ruling (pipeline/, pwml/, mapping/, rag/, curation/, llm/prompts/).

| # | sev | defect (count) | root cause | fix proposal |
|---|---|---|---|---|
| D1 | B | Wrong compartment pictures. Bacterium with an "intracellular" organelle and "organelle boundary" (menaquinone auto). Synapse inside the cell (sour-taste cell). CERT ER-to-Golgi drawn in the plasma membrane (ceramide, every band style). | `render.py:73-94` `comp_role`: "intracellular" and "synapse" become organelle; `SYNONYM_FAMILY` (`:1090`) is used only by bands (`:1100`), not by `layout_cell` (`:1121`). `render.py:704-709` `membrane_for` falls back to any membrane (`(btw or cands)[0]`). `:1128` "organelle boundary". | Map the `SYNONYM_FAMILY` cytoplasm members to the cytosol role in `comp_role` and merge them in `layout_cell`. Add synapse and synaptic cleft to "extra". In `membrane_for`, return only a membrane named for one end, else an unlabelled crossing glyph. Never print "organelle boundary" when the species is a prokaryote. Add a selfcheck rule: an organelle region whose name is in `SYNONYM_FAMILY` is a failure. |
| D2 | M | Internal jargon on the canvas. "unplaced (auto state)" in furochromone (×2) and sour-taste; "boundary (no membrane compartment recorded)" (menaquinone bands ×2); "cell type not stated" (3 cell drawings). | `render.py:172-177` (an auto state wins over its known location name); `:182`; `:959`; `:1467`. | Use the location name when the auto state has one ("cell"). Draw unknown-place lanes without a title, or titled "location not stated". Write "membrane (not named)". Show just "cell". Check: a grep for `unplaced\|auto state\|recorded\|not stated` over the 36 SVGs returns 0. |
| D3 | M | Wrong "same as T#" chips. Sour-taste 6 of 7, menaquinone 2 of 2, lipid-a 3 (T1, inner membrane to periplasm, is chipped as the same as the T2 and T4 leaflet flips): the moves differ, so the chip is false. | `render.py:308-310`: the transport signature is transporters plus cargo names, without the from and to compartments. | Add the `(a, b)` compartment pairs to the signature. Check: unit test plus a chip count. |
| D4 | M | Crossings: 70 over the 9 auto drawings (19 in coenzyme-a, 17 in lipid-a); 105 with regulation shown. Hub pile-ups: 3 arrowheads within 12 px on ceramide. | Row and port assignment: `region_rows` / `assign_rows` (`render.py:819-944`) place by predecessor only; one port per node side. | A barycentre crossing-reduction pass per tier, and spread entry ports on hubs (one port per incoming line). Target: crossings at most 35 in total and coenzyme-a at most 8, pile-ups 0. |
| D5 | M | The wrap (snake) reads backward and repeats bands. Backward arrows: chlorophyll 9/20, furochromone 6/10, coenzyme-a 5/11, ceramide 3/16. Plastid and "unplaced" bands drawn twice. A 902 px wrap connector crosses the thylakoid band. | `render.py:1058-1084` `place_tiers` (every second tier reversed); `:1027-1050` repeats bands per tier; `diagram/__init__.py:37-43` adds wrap candidates whenever the aspect is above 2.5. | Wrap left to right (carriage-return connector) or keep the snake but mark the turn. Draw a repeated band as "plastid (continued)". Route the wrap connector in the gutter, not through other bands. Add backward arrows and repeated bands to `layout_score`. |
| D6 | M | Empty space: 53 to 64% empty cells in 7 of 9; node ink 2.6 to 7.7%. Lipid-a is 4145×2620 and unreadable at page width. | Band width = the widest tier across all bands (`render.py:1021-1023`). Every band spans the full width. Shared columns force sparse bands to full width. | Per-band column packing; compact sparse bands (lipid-a inner membrane, ceramide lower bands); allow two bands side by side. Target: empty cells at most 40%, lipid-a width at most 3000. |
| D7 | M | Side molecules drawn as main nodes: ATP, AMP and PPi (enterobactin), NADH and NAD+ (ent-item6), "S-adenosyl L-methionine" and Mg2 (chlorophyll), MgCl2 (furochromone). | `vision/currency.py:9-13` is name-only (misses "adenosine triphosphate", "s-adenosyl l-methionine", Mg2+). `render.py:252-256` makes copies only for hubs (`uses > 1`). | Match currency on ChEBI and KEGG ids as well as names, and draw every currency molecule as a small stub on its reaction (PathWhiz side-molecule style), never on a main row. Check: currency nodes on main rows = 0; crossings and edge length fall on enterobactin, ent-item6, furochromone and chlorophyll. |
| D8 | M, PO | Restated steps in the data: lipid-a 30 reactions for about 9 steps; chlorophyll R8/R19 in two compartments; enterobactin R7 = R1+R2; ceramide R3 vs R5+R6, R10 vs R14; furochromone R2 vs R10; ent-item6 off-topic LDH. | Stage 1 and the merge (`pipeline/`, `service/final_payload_merge.py`). The renderer merges only exact copies (`render.py:226-241`). | PO ruling. Option (a): the renderer greys or stacks "variant" steps with the same enzyme and the same first substrate (display only, data untouched; cheap; risk of hiding a real branch). Option (b): a pipeline de-duplication by enzyme plus normalised name (biology change, needs a no-regression A/B on the 97-PWML corpus). |
| D9 | M | The readability score is blind to reading direction, repeated or jargon labels, semantic placement, pile-ups and whitespace. Auto picked the snake for furochromone over a cleaner one-row cell. | `checks/layout_metrics.py:551-559`. | Add `backward_products`, `repeated_band_labels`, `arrow_pileups`, empty-cell share and `crossband` (all computed in `scripts/extra.py` and `ink.py`), then re-tune on these 9 with the PO's eye picks as labels. |
| D10 | m | 6 truncated labels: lipid-a 5 complex names, menaquinone 1 (SEPHCHC). | `render.py:41-57` `wrap(maxlines=3)` with an ellipsis. | Widen the node to 4 lines for complexes, or show the short name with the full name in `<title>`. For LpxD named by its substrate (data): PO. |
| D11 | m | Legend gaps: the white "small" fill (H+, Ca++, ATP, NADH) is not explained; the lipid-a alias sub-labels are about 7 px and overflow their lanes. | `render.py:1832-1890` `legend_plan`; `:1111-1118` `lane_text`. | Add a legend row "small white = ion or cofactor"; cap the aliases at one line with "+2 spellings" and full text in a tooltip. |
| D12 | m | 5 lines run through text in sour-taste (and 4 in lipid-a), for example T1 through the cell title. | The router ignores text boxes of band titles and chips. | Add the title and chip rectangles as router obstacles. |
| D13 | M, PO | Location synonyms in the data: cytoplasm, intracellular and cell (menaquinone); cell vs cytosol, and synaptic vesicle vs synaptic vesicles (sour-taste); 3 spellings per inner-membrane leaflet plus "membrane" (lipid-a, 11 states). This also gives SBML 13 compartments in lipid-a. LOCATIONS.md item 1c (leaflet spellings share one key) is not visible in lipid-a's states. | `service/final_payload_merge.py:145` `location_key` (merges keys, apparently not states); Stage 1. | PO: confirm that the LOCATIONS merge is meant to collapse states. Until then the renderer and SBML exporter can merge for display (D1 and S4). |
| D14 | m | A no-op transport (sour-taste T5, H+ cell to cell) is drawn. | Data. | Renderer: draw it as a self-loop with the note "same place on both sides". PO: drop it in the pipeline. |
| D15 | M, PO | *Arabidopsis thaliana* is the second species in 5 of 9 PWMLs (menaquinone, lipid-a, ceramide, furochromone, ent-item6), and it is the species of furochromone's only biological state. It leaks from the PathBank "Unknown" placeholder protein (sentinel 9659, organism *Arabidopsis*). Not visible in the diagram; the SBML taxon is right. | `pwml/ir.py` species collection, fed by the placeholder protein rows (`final_payload.json`: `"organism": "Arabidopsis thaliana", "pathbank_species_id": 4` on SdPCS, MenI and others). | PO: the placeholder's organism must not become a pathway species (biology/pwml change). |
| S1 | M | Weak ids asserted as `bqbiol:is` (67 unverified in coenzyme-a). CHEBI:1146900 for CoA is suspect. | `clean_model/export/sbml.py:316` hard-codes `label="db"`; `_Ids.add` (`:167-176`) gates on the label only. | Write `bqbiol:is` only for confirmed or curated matches; move `legacy_pathwhiz_id_unverified`, best-effort and fuzzy ids to `bqbiol:isRelatedTo` or `t2pw:id`. The CoA ChEBI value is a mapping/PathBank-data question (PO). |
| S2 | M | Unused species: 0 to 62 per file (chlorophyll 62 of 124); no machine-readable complex membership. | `sbml.py:420-443` emits every entity. | `bqbiol:hasPart` on complexes; list unused proteins only in `t2pw:info`, or use the groups package. |
| S3 | M, PO | No stoichiometry or stated direction; every reaction `reversible="false"`. | The payload has no stated stoichiometry or direction (`sbml.py:467-475`). | PO: whether Stage 1 should extract them (`llm/prompts/`, `pipeline/`). Meanwhile, a model-level note "direction and stoichiometry not stated". |
| S4 | M | Synonym and duplicate compartments plus species copies nothing uses. | `sbml.py:286-305`. | Merge on the normalised name for export, as the bands renderer does (display-level, no biology). |
| S5 | M | Model name is the PMCID; title and PMID not used; the served file lacks omission notes. | `clean_model/builder.py:229-245` ignores `final_payload_pathway`; `vision/generate.py:136` passes no `run_dir`. | Fall back to `final_payload_pathway.{title,pmid,year,authors}`; pass the run's removed-entity report into `build_from_payload`. |
| S6 | m | 60 to 392 libsbml warnings per file; `c_unspecified_location` carries SBO:0000290; no layout or render package; interactions only in custom annotation. | `sbml.py:23`, `:374`, model attributes. | Declare substance, extent and time units and compartment `spatialDimensions`; drop the SBO term on the pseudo-compartment; optionally add the layout package from the diagram coordinates. |

## 6. Seven-day plan to "perfect" for these 9 (cheapest high-impact first)

Each day's change goes on its own `vis/` branch, with focused tests, suite2 through the queue, an independent review, and a re-draw with `C:/t/draw1203/scripts/draw.py` plus `assess/scripts/{svgm,extra,ink}.py` for the numbers.

| day | fix | items | measure, with targets for these 9 |
|---|---|---|---|
| 1 (Dec 4) | Labels and semantics, renderer only (about 40 lines): `comp_role` synonyms and synapse; `layout_cell` synonym merge; `membrane_for` with no unrelated fallback; auto-state location name; no jargon strings; transport signature with compartments. | D1, D2, D3 | Grep for jargon over 36 SVGs = 0. False "same as" chips = 0. New selfcheck rule (no `SYNONYM_FAMILY` organelle, transport membrane belongs to an end) passes 36/36. Eye check on menaquinone cell, ceramide and sour-taste. |
| 2 (Dec 5) | Score: add backward arrows, repeated bands, pile-ups, empty-cell share, cross-band lines and jargon to `layout_score`. Add the one-row cell and unwrapped bands as candidates even when the aspect is above 2.5. | D9 (enables D5) | Auto pick matches the PO's eye pick on 9 of 9 (ask the PO for picks from the 36 PNGs). Backward arrows in auto total 0 (today 24). |
| 3 (Dec 6) | Currency matched on ids and drawn as side-molecule stubs. | D7 | Currency nodes on main rows = 0. Crossings in enterobactin at most 4, ent-item6 at most 3, furochromone at most 4. Total edge length falls by at least 10%. |
| 4 (Dec 7) | Hub ports and barycentre row ordering. | D4, D12 | Crossings in auto total at most 35 (today 70); coenzyme-a at most 8; pile-ups 0; lines through text 0. |
| 5 (Dec 8) | Compaction and wrap: per-band packing; "(continued)" bands; wrap connector in the gutter. | D5, D6, D10, D11 | Empty cells at most 40% for every pathway; lipid-a width at most 3000; truncated labels 0; repeated band labels 0. |
| 6 (Dec 9) | SBML exporter: id confidence qualifier, `hasPart`, title and PMID fallback, `run_dir` passed, units, pseudo-compartment SBO term, display merge of synonym compartments. | S1, S2, S4, S5, S6 | libsbml errors 0 and warnings at most 10 per file. `bqbiol:is` only on confirmed ids (count of `legacy_pathwhiz_id_unverified` under `bqbiol:is` = 0). Model name = paper title in 9 of 9. Unused species 0 or listed in `t2pw:info`. |
| 7 (Dec 10) | Re-draw 9×4, SBML 9×, PO eye review, RESULT doc; PO rulings applied where given. | all | All targets above met; a side-by-side before and after page for the PO. |

**Needs a PO ruling (biology, do not start without it):**
- D8: de-duplicate restated steps (lipid-a, chlorophyll, ceramide, enterobactin, furochromone), or a display-only variant stack.
- D13: whether the LOCATIONS leaflet and synonym merge should collapse biological states.
- D14: drop no-op transports.
- D15: the placeholder protein's *Arabidopsis* organism leaking into the species list and furochromone's state.
- S3: extract stated stoichiometry and direction.
- The CoA ChEBI id 1146900 from PathBank.
- The off-topic LDH reaction in ent-item6.

D8 and D15 are the two that most limit "perfect" for lipid-a and chlorophyll. The renderer cannot fix them honestly.

## 7. Files

- Scripts: `scripts/msum.py` (metrics.json summary), `svgm.py` (shipped metrics and score), `extra.py` and `extra_parse.py` (new counts), `ink.py` (whitespace), `irdump.py` (IR to `ir_dump.txt`), `fpcmp2.py` (payload vs IR), `crop.py` (zoom crops), `sbmlchk_*.py` (the SBML worker's), `tab.py`.
- Data: `svg_metrics.json`, `extra_metrics.json`, `ir_dump.txt`, `sbml/summary.json`, `sbml/report.txt`, `sbml/<slug>/{served.sbml,legacy.sbml,payload.json,legacy_rep.*}`, `zoom/*.png`.
