# VIS-24 (R0) Drawing conventions: what good pathway maps do, and what we adopt

Read-only assessment. Inputs: `refs/*.md` (haiku readers), the WikiPathways reference card, `render/pathbank.py`
(PathWhiz styles mined from 16 curated PathBank SVGs, VIS-3), the 9 auto PNGs plus `furochromone_cell`,
`sour-taste_cell` and `menaquinone_spine` from `draw/base1203/png/`, ASSESSMENT-2026-12-03 section 5 (D1-D15),
`render.py` and `scout-map.md`.
Source tags: **[v]** = verified in a ref note; **[pb]** = read from `pathbank.py`; **[gk]** = from general knowledge,
not backed by the notes (the PathWhiz legend, KEGG symbol image and Reactome legend were all blocked).

## 1. Comparison by convention area

| area | good resources | our 9 PNGs |
|---|---|---|
| Main chain | KEGG, MetaCyc and PathWhiz keep one reading direction for the main line and wrap long chains with a continuation, never by reversing direction [gk]. Escher grows a linear chain and puts branches at right angles [v]. Escher's primary nodes are bigger than secondary ones [v]. | Left to right in one row is good in menaquinone cell, enterobactin, ent-item6, furochromone cell. **The snake breaks it:** the second tier reads right to left in chlorophyll (9/20 arrows backward), furochromone (6/10), coenzyme-a (5/11) and menaquinone spine. The main chain is not emphasised: it has the same weight as side branches (coenzyme-a middle band, lipid-a cytoplasm). |
| Side molecules | PathWhiz: currency compounds are small coloured pills, a separate template from main compounds, which are large structure boxes (`_compound` "currency pill", `PILL_DEFAULT`) [pb]. They sit on short side arcs, one copy per reaction [gk]. Escher: secondary nodes are smaller and can be hidden [v]. MetaCyc: ubiquitous moieties are "auxiliary" and traditionally not drawn [v]. Reactome fades ATP and water at low zoom [v, snippet]. SBGN marks a repeated entity with a clone marker [v]. | Only hubs (`uses > 1`) get local copies, and the match is on name only. Side **products** are never stubs. So AMP and pyrophosphate sit on enterobactin's main row. NADH/NAD+ are full nodes in ent-item6 and make the R7 loop. Mg2 and "S-adenosyl L-methionine" are main nodes in chlorophyll (R19, R9), MgCl2 in furochromone (R10). Furochromone's dashed SAM copies are the one place where it works. |
| Compartments | SBGN: a labelled container with a thick border, and the compartment is part of the molecule's identity [v]. WikiPathways: named outline shapes (cell double line, nucleus double ellipse, extracellular dashed) [v, card]. PathWhiz: membranes drawn as thick coloured bands with organelle art (`MEMBRANE_STYLE`, `pathbank_art`) [pb]. | The band and cell vocabulary is sound: the membrane bead band in enterobactin and sour-taste reads instantly. Wrong pictures: menaquinone has an "intracellular" organelle inside a bacterium (D1). Sour-taste cell draws the synapse inside the cell. Ceramide's CERT sits in the plasma membrane. Jargon titles: "unplaced (auto state)" ×2 in furochromone, "cell · cell type not stated" (D2). Bands holding 1 step each fill ceramide's lower half and chlorophyll's etioplast (D6). |
| Transports | SBGN: the same molecule on two sides of a membrane is two nodes joined by an arc [v]. PathWhiz: transport edges have their own colour (template 83 green) and transporters are rounded rectangles in the membrane (`PROTEIN_RECT`) [pb]. | We match SBGN and PathWhiz: T# pill in the membrane band and transporter box above it (enterobactin TonB/TolC, sour-taste OTOP1). Wrong "same as" chips on 6/7 sour-taste and 2/2 menaquinone transports (D3). Transport lines run 900-1100 px in menaquinone cell (T1, T2). The spine's "extracellular → cytoplasm" caption (coenzyme-a) is the clearest transport label we draw. |
| Cycles | Textbook, KEGG and PathWhiz draw TCA and urea as a ring [gk]. The notes verify nothing for any resource. | None of the 9 is a named cycle. Ceramide's salvage loop (sphingomyelin → ceramide, R10/R14) comes back as long backward lines into the ceramide hub. Cycles are broken by DFS back-edge removal (`assign_layers`). |
| Branches | Escher: perpendicular branches off a metabolite [v]. Branches sit next to the node they leave [gk]. | Rows go to the mean of the predecessors, with no crossing reduction (`region_rows`). Coenzyme-a's side branch has 19 crossings. Menaquinone's R13 (cytoplasm) floats apart as a second chorismate→DHNA. |
| Enzymes | SBGN: a catalysis arc ending in an open circle on the process node [v]. WikiPathways: enzyme box beside the line with the same open circle [v, card]. KEGG: the enzyme box sits on the arrow [v]. Escher: the enzyme is the arrow's label [v]. PathWhiz: green protein ellipses beside the edge, stacked ellipses for complexes [pb]. | Our open-circle catalysis matches SBGN and WikiPathways. Cost: each enzyme takes a full row, and the same complex is drawn once per reaction ("MenF complex" ×4 in menaquinone, "EntF complex" ×2). Stacks of 3 appear on chlorophyll R7, R11 and R16. Every name carries a " complex" suffix that widens the column. |
| Labels | WikiPathways: short symbols inside the box [v, card]. PathWhiz: font shrinks to fit, up to 4 lines (`_fit max_lines=4`) [pb]. Escher: the label layer can be hidden [v]. | 3 lines with an ellipsis: 6 truncated (lipid-a ×5, menaquinone SEPHCHC) (D10). Lane aliases in lipid-a are about 7 px and spill out (D11). Text is readable at page width in 7 of 9 drawings, but not in lipid-a or chlorophyll. |
| Colour / shape | SBGN: shape per class (circle = simple chemical, rounded rectangle = macromolecule, octagon = complex), in monochrome [v]. WikiPathways: one fixed palette, learned once from a legend card [v]. KEGG: green box = gene present in the organism [v]. Nicholson: colour separates catabolic from anabolic [v]. | Consistent: orange pill = molecule, blue rectangle = protein, green hexagon = complex, R#/T# pills. The white "small" fill (H+, Ca++, ATP, NADH) is not in the legend (D11). Dashed = local copy is explained. The legend says "same as R#" even where the chips are on T#. |
| Arrows | SBGN: plain consumption arc, filled arrowhead on production, open circle for catalysis, bar for inhibition, and a reversible process drawn with production arcs on both sides [v]. WikiPathways: dashed = multi-step [v, card]. PathWhiz style guide: no missing arrowheads, at most one curve per edge [v, snippet]. | Our arrows follow SBGN. Arrowheads pile up on hubs: 3 within 12 px on ceramide, 2 on enterobactin (D4). Lines run through text: 5 in sour-taste (D12). Many edges bend 3-4 times (lipid-a 68 bends), which breaks PathWhiz's one-curve rule. |
| Density | Escher: hiding secondary nodes is the main density control [v]. Reactome: overview, textbook, SBGN and detail views [v, snippet]. PathBank: a simplified wire diagram next to the full one [v, snippet]. | 50.8% empty on average, 53-64% in 7 of 9 (D6). The cause is that every band is as wide as the widest tier. We already have a core/full split (the regulation toggle), but not one for side molecules. |

## 2. Conventions we adopt (ranked by readability gain per unit of effort)

| # | convention | source(s) | fixes | task | effort | expected gain on |
|---|---|---|---|---|---|---|
| 1 | Name every region with the data's location name only. Merge location synonyms for display (cytoplasm, intracellular, cell). Synapse is a separate place, not an organelle. A transport sits only in a membrane named for one of its ends. | SBGN labelled container; WikiPathways named shapes | D1, D2, D13 (display) | R1 | S | menaquinone, sour-taste, furochromone, ceramide |
| 2 | A transport chip says where the move goes ("saliva → cell", as the spine caption does). "same as T#" only when transporter, cargo **and** both compartments match. | SBGN (place is part of identity) | D3 | R1 | S | sour-taste, menaquinone, lipid-a |
| 3 | One reading direction: every tier reads left to right. Score backward arrows and repeated band labels. One-row cell and unwrapped bands are always candidates. | KEGG, PathWhiz and textbooks [gk] | D5, D9 | R2 (score) + R5 (layout) | S (score) / M (layout) | chlorophyll, furochromone, coenzyme-a, ceramide |
| 4 | Side molecules (currency, cofactors, ions) are small per-reaction copies on short side arcs, for substrates **and** products, never on a main row. Match on ChEBI/KEGG ids as well as names. | PathWhiz currency pills [pb]; Escher secondary nodes; MetaCyc auxiliary; Reactome fade | D7 | R3 | M | enterobactin, ent-item6, chlorophyll, furochromone |
| 5 | Region titles, chips and badges are router obstacles. | PathWhiz one-curve rule (snippet) | D12 | R4 | S | sour-taste, lipid-a |
| 6 | Legend rows for every visual class in use: "small white = ion or cofactor", and "same as" worded for both R# and T#. | WikiPathways reference card | D11 | R5 | S | sour-taste, enterobactin, ent-item6 |
| 7 | Emphasise the main chain: main-chain arrows about 2.2 px against 1.3 px for the rest, and main-chain molecule labels in semibold. `main_chain()` already exists. | Escher primary nodes larger; KEGG/Michal main line [gk] | new idea (what turns into what at a glance) | new task (draw_view + CSS) | S | coenzyme-a, menaquinone, lipid-a, chlorophyll |
| 8 | Clone marker on non-currency molecules drawn more than once: a filled lower band (SBGN), with a tooltip listing the other places. | SBGN clone marker | new idea, partly D3 and D8 legibility | R3 (shares the copy logic) | S | ceramide (ceramide ×4), menaquinone (DHNA ×3), lipid-a, sour-taste |
| 9 | Spread entry ports on hubs (one port per incoming line). Barycentre row ordering per tier. | graph drawing (Sugiyama) [gk]; PathWhiz no-pile-up practice [gk] | D4 | R4 | M-L | coenzyme-a, lipid-a, ceramide, enterobactin |
| 10 | Compact enzyme tag beside the step: one box per reaction, several names stacked inside it (WikiPathways group), the " complex" suffix shown only in the tooltip. | KEGG box on the arrow; Escher arrow label; WikiPathways group | D6, D10 | new task (after R4) | M | chlorophyll (3-stacks), menaquinone, lipid-a, enterobactin |
| 11 | Per-band column packing; a sparse band shares width with its neighbour. Repeated bands are titled "plastid (continued)". | PathWhiz/KEGG compact maps [gk] | D6, D5 (labels) | R5 | M-L | lipid-a, ceramide, chlorophyll |
| 12 | Side-molecule toggle next to the regulation toggle ("hide side molecules"), giving a two-level view. | Escher hide secondary; Reactome views; PathBank wire diagram | new idea, D6 | R3 follow-up | S (after #4) | all 9 |
| 13 | A no-op transport (same place on both sides) is drawn as a self-loop with the note "same place on both sides". | none (honest display) | D14 | R5 | S | sour-taste |

Order of work matches the scout map's merge order: R1 (#1, #2) → R3 (#4, #8, #12) → R4 (#5, #9) → R5 (#6, #11, #13, layout half of #3) → R2 (score half of #3). #7 and #10 are new tasks: #7 can land any time; #10 after R4, because it changes row heights.

## 3. Conventions we deliberately do NOT adopt

- **PathWhiz look:** dark blue background, gold 9-unit edges, structure boxes for every compound [pb]. We already have a renderer that draws the PWML's own geometry this way (`render/pathbank.py`). The auto renderer's job is a fresh layout. Structure boxes would also triple node size and make D6 worse.
- **Hiding cofactors outright** (MetaCyc tradition, Escher hide). Selfcheck requires every element to be drawn, and the PO's no-regression rule applies. We draw them small (#4) and offer a toggle (#12) whose default is to show them.
- **KEGG organism colouring** (green = gene present). We have no per-organism gene-presence data. Colour would claim something we did not check.
- **Nicholson catabolic/anabolic colour.** Each drawing is one pathway, so the class would be constant. Nothing to read.
- **SBGN unlabelled square process node and strict monochrome.** Our R#/T# labels link the drawing to the reaction table and selfcheck. Fill colour is how readers tell molecule from enzyme here.
- **WikiPathways organelle art** (mitochondrion cristae, Golgi stacks). The cost is high and the gain small: bands and the cell box already carry the name. Revisit only for a cell-style hero image.
- **Ring layout for cycles.** None of the 9 has a named cycle. Effort is L: it needs cycle detection plus circular placement in bands. Defer until a TCA or urea case is in the test set.
- **Display-only stacking of "variant" steps (D8 option a).** It could hide a real branch. It needs a PO ruling and is not a convention to adopt silently.
- **Reactome zoom fading and Escher re-centring.** These assume an interactive canvas. Our PNG/SVG is static apart from the toggles.
- **Dashed arrows for multi-step processes (WikiPathways).** The data gives no lumped steps as such. Enterobactin R7 = R1 + R2 is a data question (D8), not a drawing.

## 4. Prototype ideas (best first)

**P1. Side-molecule arcs (PathWhiz style), for substrates and products.**
- *Where:* `build` (render.py 252-262), `assign_layers` 514-526, `region_rows` 920-925, `draw_view`, `node_svg`, `legend_plan`.
- *Classification.* In `build`, a participant is **side** if `is_currency(name)` matches, or if its ChEBI/KEGG id is in a new id set in `vision/currency.py`, which also holds the synonym names: adenosine triphosphate/monophosphate, s-adenosyl l-methionine, Mg2+, MgCl2, NAD(P)(H), PPi. Two exceptions stay main: a name contained in `pw_name`, and transport cargo.
- *Copies.* Every side participant gets its own copy per reaction, `inst(..., ("side", r["key"]))`, **regardless of `uses`**, with `n.side = "in"` or `"out"`.
- *Placement.* Side copies take no layer constraint (skip them in `cons`). Their layer is the junction's. They take no row cell either. In `draw_view` place them by offset, not by grid:
  - substrates at `(J.x - 0.45*COLGAP, J.y ± 0.5*rowh)`, products at `(J.x + 0.45*COLGAP, same)`;
  - use the vertical side the enzymes leave free;
  - a second side molecule on the same side stacks 22 px further out.
- *Look.* Draw each as a small pill: class `n compound side`, font ×0.8, height 20. Connect it with one quadratic Bezier from the pill to a point 18 px before (substrate) or after (product) the junction on the main edge. Products get a filled arrowhead.
- *Router.* The arcs are not routed. Add the pill rects as router obstacles so main edges avoid them.
- *Legend.* Add "small pill on a curved stub = side molecule, drawn at each step"; it replaces the dashed-copy row.
- *Selfcheck and tests.* Selfcheck already counts per-entity drawings through data-ref; check that `selfcheck.py` accepts more than one copy. Keep `test_transported_currency_keeps_its_link…` (H+ with cargo is not side).
- *Measure:* currency nodes on main rows 0; crossings enterobactin ≤ 4, ent-item6 ≤ 3, furochromone ≤ 4; total edge length down ≥ 10%; the sha pin is updated deliberately.

**P2. Carriage-return wrap with a gutter connector, and "(continued)" bands.**
- *Layout.* In `place_tiers` (1058-1085) delete the mirroring (1079-1081), so every tier starts at `x0` and reads left to right.
- *Connector.* For each edge whose ends are in tiers t and t+1, route it as a fixed orthogonal path, not through the A* router: out of the right side of the tier-t node, down the right margin (x = W − 30), left along the `TIERGAP` strip between tiers, then down into the tier-t+1 node's left side. Draw it 1.6 px with a small "↵" glyph at the turn. Add `TIERGAP` ≥ 40 so the strip is free.
- *Bands.* In `layout_bands` (1027-1039), a band whose key already appeared in an earlier tier gets the label `f"{label} (continued)"` in a lighter grey.
- *Score.* In `layout_score`, add `backward_products` × 6 and `repeated_band_labels` × 3. In `__init__._draw` (42-44), always add the unwrapped tier-1 bands and the one-row cell as candidates, even when the aspect is above 2.5.
- *Measure:* backward arrows 0/118 in auto (today 24). Chlorophyll's connector does not cross the thylakoid band. Repeated labels carry "(continued)". The auto pick for furochromone becomes cell or left-to-right bands.

**P3. Main-chain emphasis plus compact enzyme tags.**
- *Main chain (`draw_view`).* After `main_chain(m)`, mark the chain's junctions and their main substrate and product edges `e.main = True`. Render those with class `edge main` (stroke 2.2 px, arrowhead ×1.2) and all other process edges at 1.3 px. Main-chain molecules get class `n compound main` (font-weight 600).
- *Enzyme tags.* For a reaction whose enzymes have no other edges in the current view (no interactions shown, not a transporter, `len(z.cat_of) == 1`), replace the separate enzyme nodes with one `enz-tag` group directly above the junction:
  - a rounded rect, 0.85 font, the names stacked one per line, max 3 lines then "+N", with the " complex" suffix stripped for display;
  - each original enzyme keeps its `data-ref` on a `<g>` inside the tag, so selfcheck still finds it;
  - one catalysis stub with an open circle from the tag to the junction.
- *Rows.* In `region_rows`, the tag reserves one slot (`alt(0)`) instead of one per enzyme. The row height for enzyme rows becomes 0.7 × rowh when every node in the row is a tag. With regulation shown, enzymes that gain edges revert to full nodes.
- *Measure:* chlorophyll and lipid-a heights down ≥ 15%; empty share down; no new truncations; 3-stacks gone on chlorophyll R7/R11/R16.
- *Pins:* the sha pin and `test_every_style_order_and_wrap_draws_everything` must pass.

---

## Prototypes and outcome (SM-R, 2026-12-03)

- Research: 4 haiku readers (KEGG+MetaCyc, Reactome+SBGN, PathBank+WikiPathways, Escher+textbook charts); notes in
  `docs/webserver/evidence/VIS-24/refs/`. Blocked pages: PathWhiz legend (429), Reactome browser (error), KEGG legend
  (image only); claims from general knowledge are labelled in the note above.
- Prototypes on branch `vis/r0-proto` (code 2402d437, record 95f9a31d, `docs/webserver/results/VIS-24-proto.md`
  on that branch): new opt-in styles arcs, regions, cyclefan; base output byte-identical (sha pin unchanged);
  53 focused tests passed. PNGs: `C:/t/vis-runs/out/R0/proto/<idea>/<slug>.png`; metrics in
  `evidence/VIS-24/proto-metrics.md` (auto 70 crossings; arcs 143; regions 72; cyclefan 180).
- Opus verdict (`evidence/VIS-24/proto-verdict.md`): no prototype becomes a style or default. Ported ideas instead:
  arcs' paired side-molecule arches -> VIS-27 (R3); regions' boundary transports "a -> b", merged same-place lanes
  and cell-type sub-label -> VIS-25 (R1); per-band sizing -> VIS-29a (R5a). Dropped: arcs style (lipid-a 89
  crossings, 2/9 overlaps), cyclefan (180 crossings, 3/9 overlaps; no cycle of 3+ steps in the 9), regions as
  default (chlorophyll 5938 px wide).
- The prototype branch is NOT merged (opt-in code nobody calls). It stays on origin for reference.
- Follow-ups found: prototype arcs/cyclefan drew arrows starting from nothing while selfcheck passed (selfcheck does
  not check edge endpoints geometrically); metrics do not count text overlapping text (label-box overlap check
  belongs in R2).
