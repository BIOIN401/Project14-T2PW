# WikiPathways: how the drawings are read (R0 reader, VIS-24)

Read-only research. Sources: WikiPathways help and legend pages. The official legend is an image (the "Reference Card"), saved as `wikipathways-1-reference-card.png` (see the image list at the end). Most pages on the site describe editing, not layout rules, so the layout items below are mostly "not verified".

## 1. Main chain
- Direction and wrap: not verified. WikiPathways models are free-layout GPML drawings made in the editor. There is no fixed direction or grid. Layout is up to the author. Source: https://www.wikipathways.org/help.html (says models are "plain" by design, so data visualization can be emphasised).

## 2. Side molecules and cofactors
- Not verified on any page I could reach. Cofactors are drawn as ordinary Metabolite nodes (blue box) in the legend example "Acetyl-CoA" and "HMG-CoA". Source: reference card image.

## 3. Compartments
- Drawn as separate named shapes from the palette, not as bands. The reference card shows: Endoplasmic reticulum, Golgi apparatus, Mitochondrion, Sarcoplasmic reticulum, Organelle, Extracellular region (dashed rounded rectangle), Cell (double-line rounded rectangle), Nucleus (double-line ellipse), Vesicle (circle). Compartment shapes are grey outlines, not filled. Source: reference card image. The editor palette guide (https://classic.wikipathways.org/index.php/Help:Guidelines_EditorPalette) was NOT fetched (HTTP 404 on WebFetch); only a search-result summary of it was seen, so treat its statements as "search snippet, not verified on page".
- Membrane crossings: not verified.

## 4. Cycles
- Not verified. The card shows a "TCA cycle" data node as a green rounded box (a pathway-level reference), not a drawn cycle.

## 5. Branches
- Not verified.

## 6. Enzyme placement
- The card's enzymatic example puts the enzyme as a box beside the reaction line, with a catalysis circle on the line. Enzyme "HMGCS1" is a GeneProduct box on the left, joined to the arrow by a line ending in an open circle (Catalysis). Source: reference card image.
- Complexes: drawn as a grey octagon around a stacked list of member boxes (CHUK, IKBKB, IKBKG). Groups: a stacked list of boxes (AKT1, AKT2, AKT3) with no outline.
- Pathway: a green dashed-outline box holding member nodes (AKT, MAPK). Source: reference card image.

## 7. Labels
- Labels sit inside the node box. Example names are short gene and metabolite symbols (TP53, CCR5, HMG-CoA). Long-name truncation: not verified.

## 8. Colour and shape vocabulary
- Data nodes: GeneProduct, Protein, Rna are black-outlined white rectangles. Metabolite is a blue-outlined rectangle. miRNA is a magenta-outlined rectangle. Pathway and TCA cycle are green rounded (pill) boxes. Complex is an octagon. Group is a stacked list. Source: reference card image. Search-snippet only (palette guide not fetched): GeneProduct covers proteins, RNA and genes; Metabolite covers small molecules and drugs; the older palette guide adds Protein, RNA and Pathway. Source: https://classic.wikipathways.org/index.php/Help:Guidelines_EditorPalette.
- Data node state: a small circle (state badge) at the top right, or a "P" badge for phosphorylation, a triangle for activating mutation, a hexagon for inactivating mutation. Source: reference card image.
- Legend: the card above is the legend. Help page: https://www.wikipathways.org/help.html.

## 9. Arrow conventions
- Basic: general interaction (plain line), general directed interaction (arrow), multi-step or hypothetical process (dashed line), multi-step directed (dashed arrow), inhibition (bar).
- MIM interactions (Molecular Interaction Map notation): Necessary stimulation, Binding, Conversion (filled arrowhead), Stimulation (open arrowhead), Modification, Catalysis (open circle), Inhibition (bar), Cleavage, Covalent bond, Branching left/right, Transcription-translation (open arrowhead on a stepped line), Gap, Translocation, Degradation (circle with slash). Source: reference card image. Search-snippet only (palette guide not fetched): straight, curved, elbow and segmented styles exist for any interaction, straight is the default; a generic solid arrow covers translocation or activation when no MIM interaction fits. Source: https://classic.wikipathways.org/index.php/Help:Guidelines_EditorPalette.
- Reversible: not verified on the card (no reversible symbol shown). Dashed = multi-step or hypothetical.

## 10. Density and whitespace
- Not verified. Crossing avoidance: not verified.

## 11. Top conventions for a reader (WikiPathways)
1. One fixed palette for node kinds (GeneProduct / Metabolite / Complex / Pathway) that a reader learns once. Easy to copy: we can map our node kinds to a fixed style table in the SVG renderer.
2. Catalysis drawn as a line to an open circle on the reaction, separate from the substrate-product arrow. Easy to copy: add an enzyme stub that ends in a circle on the junction node.
3. Compartments as named outline shapes with a legend card. Harder to copy: our renderer uses horizontal bands, so shape-per-compartment would need a new drawing layer.

## Open questions (for the PO)
- None blocking. Cofactor and cycle conventions are not verified for WikiPathways; they would need a real example pathway, which was not reached in this run (network flaky on wikipathways.org index pages).

## Images saved
- `wikipathways-1-reference-card.png`: WikiPathways Reference Card (legend). Source: https://www.wikipathways.org/assets/img/help/WikiPathwaysReferenceCard.png (linked from https://www.wikipathways.org/help.html). Licence: WikiPathways content is CC0 per the brief; the licence was not verified on a page in this run.
