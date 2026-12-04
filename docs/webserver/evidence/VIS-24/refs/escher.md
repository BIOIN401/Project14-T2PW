# Source: Escher (escher.github.io, escher.readthedocs.io)

Licence: Escher is MIT-licensed software. No example map images were saved (not needed for the reading; the
maps can be reproduced from the web editor if the renderer team wants a visual reference).

Pages read:
- https://escher.readthedocs.io/en/latest/ (landing page)
- https://escher.readthedocs.io/en/latest/getting_started.html (sections 1.4, 1.6, 1.7, 1.8, 1.9, 1.11)
- King et al. 2015, PLOS Comput Biol 11(8): e1004321, https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004321
  (PMC copy was blocked by a bot-check page, so the PLOS copy was used.)

## 1. Main chain: direction and layout
- Not verified: a fixed reading direction (left-right or top-down). The guide does not state one.
- Layout is semi-manual. The paper says users "draw pathways in a semi-automated way": pressing Enter repeatedly
  adds the top suggested reaction, "which can draw a linear pathway or perpendicular branches from a metabolite"
  (paper, "Building pathway maps").
- Getting-started 1.7: "Escher will try to intelligently maintain the shape of the reactions" when aligning.
- Rotate mode rotates about a movable centre: "drag the red crosshairs to change the center of the rotation" (1.7).
- Wrapping of long chains: not verified.

## 2. Side molecules and cofactors
- The guide never names ATP, NADH, H2O, Pi or CoA, and does not say whether they are duplicated per use.
  Not verified.
- Verified mechanism: each metabolite is a "primary" or "secondary" node. "Primary nodes are larger, and secondary
  nodes can be hidden in the Settings menu" (1.7). View option hides them: "hiding all secondary metabolites and the
  paths connected to them" simplifies the map (1.11.1).
- Rotate-reactant-locations: a chosen reactant becomes "primary and centered", which lets a reader follow one
  metabolite along a pathway (1.7).
- The paper's figure captions say "the secondary nodes were hidden to simplify the visualization." It does not
  define which molecules are secondary.

## 3. Compartments
- Only background-image import is documented: it "allows users to simulate different biological compartments"
  (1.4). No box, band or membrane convention is described.
- The paper lists "compartment membranes" under future improvements, i.e. not a current feature.
- Transport across a membrane: not verified (no description found).

## 4. Cycles (TCA, urea)
- Not verified. No cycle-specific drawing rule found in either source.

## 5. Branches
- Paper: perpendicular branches from a metabolite are created by the suggestion mechanism (see section 1). Whether
  they fan or sit in rows: not verified.

## 6. Enzyme placement and labels
- Reaction data drive "the color, thickness, and labels of reaction arrows" (1.6). Enzyme/EC/gene labels are shown
  on the arrow as its reaction label. The reaction name is the arrow label; gene reaction rules appear "below the
  reaction labels" (1.11.1).
- Complexes: not verified.
- Where labels go relative to the arrow when crowded: not verified. The paper says label size was enlarged by hand
  for the published figure: "the text labels of the high flux reactions were made larger for the figure". So
  default label sizing is not a readability feature.

## 7. Labels and font size
- Labels can be hidden (1.11.1). Otherwise: default font size relative to nodes, abbreviation and truncation
  rules: not verified.
- Text annotations are free canvas objects added in Text mode (1.7).

## 8. Colour and shape vocabulary
- Metabolites are circles. Reaction arrows carry the reaction data. Data overlays change "the color, size, and
  labels of metabolite circles" (1.6) and "the color, thickness, and labels of reaction arrows".
- Missing data shows as "nd" = no data (1.6).
- Comparison mode: Fold Change, Log2(Fold Change), Difference (1.6.2). Gene data: OR rules sum, AND rules use the
  mean by default or the minimum (1.6.3).
- Colour encodes data, not compartment or class. Paper Fig 2C: green = down, red = up, based on log2 fold change.
- A legend for the shape vocabulary: not verified (none found).

## 9. Arrow conventions
- Reversible vs irreversible drawing, arrowhead style, dashed multi-step arrows, inhibition/activation: not verified.
  The guide does not describe arrowhead styling. Reaction curves have draggable control points (1.9: "drag the red
  and blue circles to adjust the shapes of the reactions curves").
- The paper describes reactions as "transformations from a set of reactants to a set of products" with no
  arrow-style detail.

## 10. Density and whitespace
- Hiding secondary metabolites is the main density control (1.11.1, paper).
- Node spacing, crossing avoidance: not verified.
- Align tools (horizontal/vertical line-up of selected nodes) exist (1.7).

## 11. Three conventions that most help a reader follow the pathway
1. **Primary vs secondary nodes with a hide toggle.** Only the main-line metabolites are big and labelled; side
   molecules can be hidden to show just the chain. Copy cost: LOW. Add a `secondary` flag to each drawn metabolite
   and a show/hide setting in the renderer.
2. **Re-centring on a chosen reactant (rotate reactant locations).** Makes the followed metabolite the focus so
   the reader tracks what turns into what. Copy cost: MEDIUM. Needs a per-view focus node in the SVG layout.
3. **Reaction-arrow label drawn on the arrow, with data mapping to arrow thickness/colour.** Keeps the enzyme name
   at the step it belongs to. Copy cost: LOW-MEDIUM. Our junction nodes already carry the reaction; put the enzyme
   label on the connecting segment, not in a separate legend.

Not copied from Escher: compartments (not described as a feature), so Escher gives no model for T2PW's
horizontal compartment bands.
